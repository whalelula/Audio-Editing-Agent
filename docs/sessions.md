# 终端会话

模型配置与单次运行相同：主 Agent 使用 `dsh`，PE 保留 `deepseek` 配置。准备主 Agent 与当前 Qwen provider。chat 显示会话界面前加载 enabled 中的全部音频模型；查看列表、创建空工程和删除会话不执行推理。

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

所有新建工程都从空 Playlist 开始：`--audio` 输入仅导入素材库并记录为 `original_sample_id`，`--reference-audio` 输入记录为 `reference_sample_id`，用于目标声音参考。两者均不自动播放，也不预留静音时长。Agent 通过 `playing_add` 显式加入需要输出的片段，首次加入时按该素材初始化输出采样率和声道数。

同一 CLI 串行执行。执行中 `Ctrl+C` 取消当前请求，等待工具停止并恢复工程后返回输入界面；空闲时 `Ctrl+C` 或输入结束会退出。取消当前轮不会关闭服务；退出时停止本次新启动的服务，保留预先启动的服务。

## 每轮如何保存

每条普通消息都是一次自主音频任务，可编辑、生成或分析。任务关键证据不足时停止该轮，不向用户追问。每轮重新加载配置指定的核心 skill，建立新的 todo 计划并获得音频工具和引擎调用预算；是否继续修改由同一个 LLM 按 skill 判断。计划更新在终端显示，并保存于原生会话。

每轮开始将工程状态保存到 `before.json`，后续轮次继承已接受的 Playlist，不重新清空。开始时不自动混音、写入 `baseline.wav` 或导入比较素材；新建执行状态和发送给 DS 的任务信息不包含 `baseline_sample_id`。需要听取当前编排时，可按需使用 `mixing_render`，再用 omni-lens 观察渲染结果；原始素材和目标参考也可按需直接观察。空播放状态可以保存并继续下一轮。编辑引擎仍修改源 AudioSample；音量、速度和音高等播放属性仍由 playing/DSP 管理。

显式完成并正常结束的一轮以 `completed` 更新工程。speech skill 要求音频修改导出；纯分析或无需修改可无导出完成。未导出且播放未变时保留原输出指针，播放已变则清空旧指针。未调用完成工具时为 `incomplete`；主动停止、运行错误和用户取消也不采用本轮修改。观察和评审单独记录；完成报告保留相关评审，评审不作为自动保存门槛。原始资产、候选和操作记录仍保留；下次指令可以明确要求使用已有候选。上一轮或同一轮 AuK 输出均可继续编辑；优先从编辑前素材重试是 skill 建议，不是工具限制。仅 `completed` 表示任务完成。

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

`resume` 保持同一个应用 ID 和 `dsh_session_id`，通过官方控制器恢复历史。`fork` 只能从已结束的一轮创建：先独立复制音频工程与素材，再调用官方分叉接口，将原生子会话保存完成后登记到会话列表。原生子 ID 由官方生成，与终端显示的应用 ID 分开记录。复制失败时不创建原生子会话；登记失败时释放官方控制器及其原生写入者，再清理本次创建的私有分支；共享进程保持运行。不保存或重放 `seed.json`、`conversation-seed.json`。

分叉不会启动子会话推理。同一次 chat 的所有工程共用一个 DSH 进程、启动配置和工具后端。切换前停止旧会话接收工具请求，清空排队任务，等待原生历史保存以及 Python 中已开始的工具全部结束。每次绑定都有新的编号；延迟到达的旧请求不能修改新工程。音频资产是独立文件，工程及报告中的内部路径已改为子工程路径。旧对话文本中的历史路径不改写；工具以当前工程资产 ID 为准。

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

删除需要输入 `yes`。除目标音频目录外，还清理该 `dsh_session_id` 及同一 cwd 下归属它的原生子 Agent 日志；独立 `/fork` 分支、其他音频工程、共享附件、外部输入、模型和服务不受影响。RC2 没有公开物理删除接口，因此这一步由小型本地适配器完成：先停止所有原生 Agent，释放并重新创建官方控制器；DSH 进程、后端和工具保持不变。随后取得全部相关官方文件锁，再删除选中数据，保留锁文件与其目录。普通切换保留空闲 Agent 和应用会话锁；RC2 的写入者由控制器持有，仅释放 Agent 本身不足以进行删除。任何选中会话仍有写入者时，删除失败且不移除音频工程。

默认会话库按启动时工作目录区分，可用 `--sessions-dir` 指定，也可在配置中填写 `sessions_dir`；配置内相对路径以配置文件目录为基准。本版本不支持旧会话元数据或旧 DSH 日志迁移；使用新会话库，可把旧输出作为 `/new --audio` 的输入。

## dsh 接入

交互和单次入口通过项目内 session-control 插件调用完整的官方 session-controller。整个 chat 跨会话复用同一个 dsh 进程和工具后端；退出时统一释放。单次 run 使用同样的显式会话身份与请求编号校验，任务结束时释放进程和后端。没有修改官方 dsh 源码，也没有重新实现 LLM 决策循环。

Python 负责会话列表、音频工程、逐轮保存和终端输入。会话管理命令不会暴露给 LLM；LLM 可使用配置允许的 separation、editing、generation、playing、omni-lens 音频工具，以及 workflow 完成和停止工具。原生工具还包括 skill、todo_write，以及启用委派时的 subagent、subagent_fork。同次 chat 的所有会话共用已准备的模型服务，切换、恢复和分支不会重复加载。退出只停止本次新启动的服务；通过 models start 预先启动的服务继续运行。

完整音乐观察和 MIDI 随工程复制、恢复与取消保留；只在原对象、原范围、参数及模型配置一致时复用缓存。MIDI 和 DSP 时间已经是原素材秒数，MOSS 回答的 excerpt 时间需对应输入 offset 换算一次。
