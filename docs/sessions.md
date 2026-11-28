# 会话与独立音频工程

模型配置与单次运行相同：router 和 worker 使用 `dsh`，PE 保留 `deepseek` 配置。启用 Listener Expert 时，MOSS-Audio 和 Qwen 听同一音频区间，Qwen 参考 MOSS 原文和任务要求推理。听感冲突时以 MOSS 原文为准。chat 显示会话界面前加载 enabled 中的全部音频模型；查看列表、创建空工程和删除会话不执行推理。

```bash
./run chat
```

`./run` 不带子命令也进入会话界面。原有 `run`、`render`、`doctor`、`models` 命令继续保留。`--config` 放在子命令前。

## 命令

| 命令 | 行为 |
| --- | --- |
| `/new --audio /path/input.wav` | 导入原始素材，创建空 Playlist 并切换过去 |
| `/new --reference-audio /path/reference.wav` | 创建声音参考工程，参考不进入播放 |
| `/new` | 创建空工程，用于 TTS |
| `/sessions` | 显示完整 ID、首条指令摘要、最近状态和更新时间 |
| `/resume ID` | 继续同一会话，保留历史和当前工程 |
| `/fork` | 复制当前会话最近已结束的一轮，创建独立分支 |
| `/delete ID` | 显示目录并要求输入 `yes`，随后永久删除 |
| `/help`、`/exit` | 帮助、退出 |

带空格的路径使用引号。首版只在 `/new` 时导入外部音频；后续可使用工程内已有素材和模型输出，不提供追加外部素材命令。

所有新建工程都从空 Playlist 开始：`--audio` 输入仅导入素材库并记录为 `original_sample_id`，`--reference-audio` 输入记录为 `reference_sample_id`，用于目标声音参考。两者均不自动播放，也不预留静音时长。Agent 在 `run_python` 中通过 `project.add_clip()` 显式加入需要输出的片段，首次加入时按该素材初始化输出采样率和声道数。

终端 `chat` 逐条执行普通消息，完成当前轮后才读取下一条输入。执行中 `Ctrl+C` 取消当前请求，等待工具停止并恢复工程后返回输入界面；空闲时 `Ctrl+C` 或输入结束会退出。取消当前轮不会关闭服务；退出时停止本次新启动的服务，保留预先启动的服务。

同一个 DSH 进程可同时运行多个独立 session，每个 session 绑定自己的音频工程、对话历史、轮次和输出。终端中的当前会话只决定下一条输入交给谁；Python 调用可并发执行不同会话，见下例。每个 DeepSeek worker 的委派归属于发出请求的 router 会话。

## Python 并发使用

复用一个 `SessionCoordinator`，分别保存 `activate()` 返回的会话句柄，再从不同线程调用各自的 `execute()`。选择 B 后，A 的句柄仍绑定 A 的工程，不需要重新激活。配置、模型服务、HTTP 后端和 DSH 进程共用；每个会话的工程和执行状态独立。

```python
from concurrent.futures import ThreadPoolExecutor

from speech_agent.configuration.loader import load_config
from speech_agent.execution.session_store import SessionStore
from speech_agent.execution.sessions import SessionCoordinator
from speech_agent.interfaces.http import backend
from speech_agent.models.lifecycle import prepared_model_services

config = load_config()
store = SessionStore(config.get('sessions_dir'))

with prepared_model_services(config), SessionCoordinator(
    store, config, backend_factory=backend
) as runtime:
    a_id = runtime.create(audio='/path/a.wav', render_limits=config.get('render_limits'))
    b_id = runtime.create(audio='/path/b.wav', render_limits=config.get('render_limits'))
    a = runtime.activate(a_id)
    b = runtime.activate(b_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(a.execute, '将音量降到原来的一半，其他保持不变')
        future_b = pool.submit(b.execute, '将音量提高 20%，其他保持不变')
        report_a = future_a.result()
        report_b = future_b.result()

    report_a_next = a.execute('在当前结果上将音量提高 10%，其他保持不变')
```

音频路径替换为实际输入，`sessions_dir` 等运行设置沿用项目配置。同一会话每次只能运行一轮，重复并发调用同一句柄会报错；不同会话可各自等待模型、运行工具并保存结果。`runtime.active` 只记录当前选择，不决定已有句柄的执行目标。`execute(..., on_event=...)` 的回调只接收该会话的事件。

不同会话的工具按工程分别加锁。共用模型服务时，请求是否排队仍由模型服务决定；多 session 不改变模型服务的推理并发设置。

需要从其他线程取消 A 时，调用 `runtime.quiesce(a)`：只停止 A 接收新工具请求，取消其原生轮次并等待已开始的 Python 工具结束，B 可继续执行。等 A 的 `execute()` 返回后，才能开始 A 的下一轮。不传句柄的 `runtime.quiesce()` 和关闭协调器会作用于所有会话。

## 每轮如何保存

每条普通消息都是一次自主音频任务，可编辑、生成或分析。任务关键证据不足时停止该轮，不向用户追问。每轮重新加载配置指定的核心 skill，建立新的 todo 计划并获得音频工具和引擎调用预算；是否继续修改由同一个 LLM 按 skill 判断。计划更新在终端显示，并保存于原生会话。

工具与引擎预算分别由 `limits.max_tool_calls` 和 `limits.max_engine_calls` 配置，各轮独立计数。`workflow_finish` 和 `workflow_stop` 也消耗工具预算；预算用尽后，后续调用返回 HTTP 400。未产生有效完成或停止记录便正常结束 DSH 对话时，该轮按 `incomplete` 保存，恢复本轮开始前的播放状态并保留候选，不自动导出。

每轮开始将工程状态保存到 `before.json`，后续轮次继承已接受的 Playlist，不重新清空。开始时不自动混音、写入 `baseline.wav` 或导入比较素材；新建执行状态和发送给 DS 的任务信息不包含 `baseline_sample_id`。需要听取当前编排时，worker 可在其私有工程用 `result = render_mix()` 获得可试听的 `sample_id`，再调用 `ask_listener_experts`。从根工程发起委派时，`input_ids` 接受工程素材 ID；原始素材和目标参考也可按需直接观察。空播放状态可以保存并继续下一轮。模型编辑产生新 AudioSample。DeepSeek 可用 `project.update_clip()` 更新播出时的音量、速度和音高。

显式完成并正常结束的一轮以 `completed` 更新工程。router 的收尾技能要求导出已修改的播放列表；纯分析或无需修改可无导出完成。未导出且播放未变时保留原输出指针，播放已变则清空旧指针。未调用完成工具时为 `incomplete`；主动停止、运行错误和用户取消也不采用本轮修改。观察和评审单独记录；完成报告保留相关评审，评审不作为自动保存门槛。原始资产、候选和操作记录仍保留；下次指令可以明确要求使用已有候选。上一轮或同一轮 AuK 输出均可继续编辑；优先从编辑前素材重试是 skill 建议，不是工具限制。仅 `completed` 表示任务完成。

各轮分别保存：

```text
.speech-agent/sessions/<session-id>/
  session.json                  会话摘要、原生 ID 与最近状态
  project/
    project.json                当前工程
    assets/                     原始素材和衍生音频
    midi/                       完整转录的不可变 JSON/SMF（若有）
    renders/、work/、events/    渲染、模型候选和操作记录
    turns/<turn-id>/
      before.json              本轮开始状态
      candidate.json           本轮产生的工程状态
      after.json               最终采用或恢复的工程状态
      report.json              完成状态、committed、输出路径及评审
      output.wav               本轮候选输出（若生成）
```

以 `report.json` 的 `committed` 判断该结果是否成为当前工程。存在 `output.wav` 不代表质量已验证。历史输出不被下一轮覆盖，已有 session 的历史文件不迁移或删除。若进程异常退出，恢复时依据 `before.json` 回退未完成的一轮，不自动重跑推理。

## 恢复、分叉与删除

`resume` 保持同一个应用 ID 和 `dsh_session_id`，通过官方控制器恢复历史。`fork` 只能从已结束的一轮创建，而且同一协调器的其他会话也必须没有运行轮次；不满足时直接报错。分叉先独立复制音频工程与素材，再调用官方分叉接口，将原生子会话保存完成后登记到会话列表。原生子 ID 由官方生成，与终端显示的应用 ID 分开记录。复制失败时不创建原生子会话；登记失败时释放官方控制器及其原生写入者，再清理本次创建的私有分支；共享进程保持运行。不保存或重放 `seed.json`、`conversation-seed.json`。

分叉不会启动子会话推理。同一个 `SessionCoordinator` 中的所有工程共用一个 DSH 进程、启动配置和工具后端。新建、切换或恢复一个会话只改变当前选择，不取消其他会话的执行。每个原生 root session 保留自己的音频绑定和绑定编号；工具按 `root_id` 与 `generation` 路由到对应工程，延迟到达的旧编号请求会被拒绝。重新绑定同一会话前，先停止该会话接收工具请求，清空其排队任务，等待原生历史保存和已开始的 Python 工具结束。音频资产是独立文件，工程及报告中的内部路径已改为子工程路径。旧对话文本中的历史路径不改写；工具以当前工程资产 ID 为准。

一个会话库共用以下原生位置，保持官方 fork/resume 所需的存储和工作目录身份：

```text
.speech-agent/sessions/
  dsh-home/                     共享的 dsh 配置、附件等
    profiles/                   本次 chat 唯一的工具与控制器配置
    control-logs/               本次共享进程的诊断日志
  dsh-workspace/                固定原生 cwd，不是某个音频工程
  dsh-sessions/<project-key>/<native-id>/
    session.v4.jsonl            官方 V4 完整历史（未压缩）
    session.lock                官方写入锁
  session-<app-id>/             各自独立的音频工程
```

删除需要输入 `yes`。同一协调器的所有会话必须结束当前轮次；存在运行轮次时直接报错，不自动取消其他会话。除目标音频目录外，还清理该 `dsh_session_id` 及同一 cwd 下归属它的原生子 Agent 日志；不会删除独立 `/fork` 分支、其他音频工程、共享附件、外部输入或模型，也不会关闭服务。

RC2 没有公开物理删除接口，因此这一步由小型本地适配器完成：确认全部轮次结束后，释放并重新创建官方控制器；DSH 进程、后端和工具保持不变。随后取得全部相关官方文件锁，再删除选中数据，保留锁文件与其目录。其他会话的工程和句柄保留，下次执行时恢复各自原生绑定。普通切换保留空闲 Agent 和应用会话锁；RC2 的写入者由控制器持有，仅释放 Agent 本身不足以进行删除。任何选中会话仍有写入者时，删除失败且不移除音频工程。删除与分叉失败清理都需要全局释放这些写入者，因此两者要求其他会话空闲；这不限制不同会话正常并发执行。

默认会话库按启动时工作目录区分，可用 `--sessions-dir` 指定，也可在配置中填写 `sessions_dir`；配置内相对路径以配置文件目录为基准。本版本不支持旧会话元数据或旧 DSH 日志迁移；使用新会话库，可把旧输出作为 `/new --audio` 的输入。

## dsh 接入

交互和单次入口通过项目内 session-control 插件调用完整的官方 session-controller。一个协调器为各个独立 root session 保留绑定，跨会话复用同一个 dsh 进程和工具后端；关闭协调器时统一取消所有会话并释放。单次 run 使用同样的显式会话身份与请求编号校验，任务结束时释放进程和后端。没有修改官方 dsh 源码，也没有重新实现 LLM 决策循环。

Python 负责会话列表、音频工程、逐轮保存和终端输入。会话管理命令由用户调用。router 可使用 `skill`、`todo_write`、`delegate_audio_edit` 及获准的工程工具。DeepSeek worker 在私有会话内选择音频工具，按需启用 Qwen 感知，完成委派后向 router 回报结果。根工程的完成和停止由 router 决定。同次 chat 的所有会话共用已准备的模型服务，切换、恢复和分支不会重复加载。退出只停止本次新启动的服务；通过 models start 预先启动的服务继续运行。

已保存的音乐观察和 MIDI 随工程复制与恢复保留。工程 MIDI 使用原素材秒数，基于片段独立计算的波形特征和模型输出需按所选起点换算。
