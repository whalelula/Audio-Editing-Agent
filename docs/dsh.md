# dsh 音频专用运行方式

本项目固定使用官方 `@deepseek-ai/dsh@0.2.0-rc.2` 发布包，对应 commit `639ed015397290b3745d163aafe02ffee4aa3f84`。加载官方编译后的公开导出，保留完整 session-controller、Agent 执行循环、会话日志、skills、todo 和上下文压缩；官方源码不作修改。

`./run run` 与 `./run chat` 使用同一个项目内 JSONL 传输插件，由它调用官方 session-controller。Python 管理音频工程与终端输入，不重写原生会话创建、恢复或分叉。一个 DSH 进程可保留多个独立 root session，各自绑定一个音频工程。没有 Shell、任意文件编辑或人工问答工具。多轮、分叉和 Python 并发用法见 [会话说明](sessions.md)。

## 安装与运行

在项目根目录使用统一入口：

```bash
./scripts/setup_env.sh
./run doctor
./run run --audio /path/input.wav --instruction '将音量减半' --output-dir runs/example
```

安装位置由安装记录决定；`--runtime` 支持自定义目录。Node 固定 24.19.0，Linux x64 使用与发布包匹配的官方 native addon，不下载 Electron 或浏览器。项目 TypeScript 插件安装时编译，运行时不依赖 `tsx` 或上游 `/src` 路径。重复安装验证固定版本、编译入口和实际文件锁能力，不自动升级。

主 Agent 配置独立于 PE：

| 配置 | 默认值 | 用途 |
| --- | --- | --- |
| `dsh.model` | `deepseek-flash` | DeepSeek router 和 worker |
| `dsh.reasoning_effort` | `high` | 推理强度：`off`、`low`、`high`、`max` |
| `dsh.base_url` | `https://api.deepseek.com/anthropic` | DeepSeek Messages 接口 |
| `dsh.api_key_env` | `DEEPSEEK_API_KEY` | 读取主 Agent 凭据，可与 PE 共用 |
| `dsh.max_tokens` | `32768` | 每次模型回复上限 |
| `deepseek.model` | `deepseek-flash` | 保留现有 PE 配置 |
| `deepseek.base_url` | `https://api.deepseek.com` | 保留现有 PE 接口 |

对应主 Agent 环境变量为 `DSH_MODEL`、`DSH_BASE_URL`、`DSH_API_KEY_ENV`、`DSH_MAX_TOKENS`。与其他配置一致，优先级为默认值、环境变量、本机 JSON、显式 `--config`；后者覆盖前者。`api_key_file` 可指定只含 token 的凭据文件。凭据与本次音频服务 token 通过环境传入，不写入 profile、skill 或安全配置记录。

`dsh.reasoning_effort` 通过 JSON 设置，没有对应环境变量；默认配置、本机 JSON、显式 `--config` 依次覆盖。它映射为官方模型连接插件的 `reasoningEffort`，作为router 和历史摘要的共同默认强度，沿用官方继承与覆盖规则。`off` 关闭推理；`low`、`high`、`max` 开启对应强度。不填写时仍使用 `high`，非法值在启动前报错，不另设 `thinking` 开关。例如在 `config/local.json` 的 `dsh` 中设置 `"reasoning_effort": "max"`。修改后需重新启动 run 或退出并重新启动 chat，音频模型服务无需重启；已有会话记录不会被改写。

`dsh` 还提供 `runtime_dir`、`timeout_seconds`、`tool_timeout_seconds`、`bundle_dir` 和 `compaction` 参数；默认单个音频工具 2500 秒，总任务 7200 秒。官方 token-meter 和 compaction-basic 在两种入口均启用。长对话需要压缩时由官方机制整理历史；当前音频工程事实、任务要求及权限仍由项目插件提供，工程状态不从压缩摘要恢复。安装记录管理发布包与 Node 路径，用户模型配置不能覆盖这些路径。

单次任务的完整日志位于输出工程 `.dsh/sessions/`；交互会话使用会话库共享的 `dsh-sessions/`，每个原生 ID 有独立日志。stdout 进度不能代替完整记录。每次进程启动使用独立 profile。同一协调器的会话共用一个 dsh 进程和后端地址。各 root session 的原生绑定、历史、任务、事件与工具请求分别保存；切换只改变当前选择，不取消其他会话。Python 保存 `activate()` 返回的各个句柄后可并发 `execute()`；终端 `chat` 仍逐条读取和执行输入。

两个入口都把用户请求和工程信息交给 DeepSeek router。需要听音、正式转录、生成或模型编辑时，router 调用 `delegate_audio_edit`。DeepSeek worker 在同一委派内选择每次工具调用并读取原始结果。支持听评的工具可随调用启用 Listener Expert，由 MOSS-Audio 和 Qwen 听同一音频区间。Qwen 根据 MOSS 原文和任务要求推理，听感冲突时以 MOSS 原文为准。交互模式在同一音频工程的多轮间复用 DSH 进程。

## 插件与权限

separation、editing 和 generation 提供 SAM、AuK、Stable Audio 和 ACE-Step。moss-transcribe 提供正式转录，listener-experts 返回 MOSS-Audio 的观察和 Qwen 的判断。python 插件向两个角色提供 `run_python`。workflow 的 `workflow_finish` 和 `workflow_stop` 由 router 使用。

`run_python` 的代码绑定当前角色的工程。可读取已导入的素材，用 NumPy 或 SciPy 测量和处理波形，按 AudioClip 属性调整播放，在 `render_mix()` 成功后取得本轮渲染 ID。只有 worker 可从私有混音获得可发布的素材 ID。完整用法见[工程 Python 示例](architecture.md#工程中的-run_python)。

工具通过仅监听本机的 Python 服务调用，携带本次运行的授权 token。后端按 `root_id` 和 `generation` 找到该轮的工程和执行上下文，拒绝过期或缺少身份的请求。模型只能使用自己工程中已有的资产 ID，不能访问任意文件。router 独占根工程的完成、停止及最终交付；worker 可编排私有播放列表并向 router 发布候选。

同一工程的 Python 音频调用由工程锁串行执行，不同工程可同时运行。共用模型服务的排队与执行上限由服务配置决定。`workflow_stop(reason)` 用于关键信息不足时以 `uncertain` 结束根任务，并保存停止报告。

## 提示与官方 skills

| 内容 | 提供方式 |
| --- | --- |
| Harness 身份、音频 Agent 身份、模型和工作目录 | 官方 system-prompt |
| 启用插件的说明 | `systemPrompt.section()`，进入 system |
| 插件运行上下文 | `systemPrompt.context()`，由官方机制放入 user 上下文 |
| 当前角色的身份与顶层技能正文 | 安装包中的 role 插件读取对应 Markdown 并加入该角色的 system 提示 |
| 角色按需调用 `skill` 获取的专题正文 | tool message |
| 工具名称、参数和描述 | 原生请求的独立 `tools` 字段 |
| 用户指令与本轮工程事实 | user message，不再复制流程规则 |

[角色清单](../dsh_plugins/cordis.patch.yml)分别注册 `sound-router` 的四项顶层技能和 `sound-worker` 的七项顶层技能。worker 另有 16 个按需读取的生成与编辑专题。启动时从 `dsh.bundle_dir` 选定的安装包读取角色资源。具体文件和分工见[角色技能说明](sound-editing-superpowers.md)。

router 使用计划跟踪根任务。官方 `todo_write` 使用 `todos: [{content, status}]`，状态为 `pending`、`in_progress`、`completed`，每次替换完整列表，最多一个进行中步骤。`run` 和 `chat` 都在终端实时显示更新；`run` 将进度写到 stderr，stdout 保持为最终 JSON 报告。原生会话保存计划历史，恢复和分叉会保留。新一轮开始时重置当前计划。todo 只记录计划，不强制音频操作顺序。

两个入口都只保留明确完成的播放修改。未完成、停止、报错或取消时恢复任务前的播放列表，候选音频仍保留。单次 `run` 的最终报告和成功输出仍位于工程根目录，恢复记录位于 `turns/`。

## 项目 JSON 与外置描述

配置通过项目 JSON 合并。`config/profiles/speech.json` 选择 SAM/AuK，`all-audio.json` 另启用 Stable Audio 和 ACE-Step。两者都使用同一对角色。本机配置保存路径、设备和凭据。下面的示例将音频模型工具限制为 ACE-Step 编辑。

```json
{
  "model_services": {"enabled": ["ace_step"]},
  "plugins": {
    "editing": {
      "enabled": true,
      "tools": ["ACEStep-edit-tool"],
      "system_file": "../resources/prompts/plugins/editing/system.md",
      "tools_file": "../resources/prompts/plugins/editing/tools.json"
    },
    "separation": {"enabled": false},
    "generation": {"enabled": false}
  }
}
```

对象字段逐项覆盖；`tools` 数组整体替换，`[]` 表示不开放工具。音频工具取插件开关、工具列表、模型开关与角色清单的交集。HTTP 后端和 DSH 注册都检查角色权限。router 需要 workflow 的 `workflow_finish` 和 `workflow_stop`。

| 要修改的内容 | 默认文件 |
| --- | --- |
| 角色身份说明 | `dsh_plugins/roles/router/persona.md`、`dsh_plugins/roles/worker/persona.md` |
| 某个插件的 system 说明 | `resources/prompts/plugins/<插件名>/system.md` |
| 工具及参数描述 | `resources/prompts/plugins/<插件名>/tools.json` |
| router、worker 的各项技能 | `dsh_plugins/roles/router/`、`dsh_plugins/roles/worker/` |
| 角色技能注册 | `dsh_plugins/cordis.patch.yml` |

工具描述按工具名填写；参数说明通过 JSON Pointer（从参数结构根开始的路径）定位。例如：

```json
{
  "AuK-edit-tool": {
    "description": "编辑已有语音，返回新的完整音频资产。",
    "parameter_descriptions": {
      "/properties/instruction": "要执行的语音修改要求。"
    }
  }
}
```

描述文件必须覆盖该插件所有实际启用的工具；可以保留该插件中未启用工具的描述。未知工具、错误参数路径、空描述会报错。参数类型、必填项及执行检查仍由 Python 定义，修改文字不会改变工具接口。

配置先合并后解析路径，每个相对路径以其所在配置文件为基准。被覆盖的旧路径不参与校验。run/chat 入口准备 enabled 中的全部模型并检查其路径；每轮任务检查实际可用工具涉及的服务，取消后允许模型进程重新加载；显式 `models start --engine sam` 则检查 SAM，即使模型开关中没有它。停止服务不要求权重路径有效；查询运行中服务时，无法比较配置会显示 `configuration_error`。修改配置或插件描述后，单次 run 需重新启动；交互模式需退出并重新启动 chat。同一次 chat 内新建、切换、恢复会话或开始下一轮都不会刷新已有配置和工具定义。

要改变某个角色的工具，请同时核对其 `loop.router_tools` 或 `loop.worker_tools` 与插件配置。`perception` 是部分 worker 模型工具可选的前后听评参数。SAM 直接调用，由 SAM Judge 和 CLAP 选择候选，见 [Qwen 使用说明](qwen.md)。

## 完成条件

Agent 显式调用 `workflow_finish(summary, render_id?)` 后，任务状态为 `completed`；完成报告保留当前轮次、当前导出的最近 `review`，没有评审时为 null。结束工具检查当前导出身份，不渲染、不自动判定质量。修改播放后需当前导出；分析或无需修改的任务允许只提供 summary。仅结束对话而未明确完成，状态为 `incomplete`。

## DeepSeek worker 委派与能力配置

router 用 `delegate_audio_edit` 提供目标、音源、保留项和验收要求。每次委派创建新的 DeepSeek worker 会话和私有工程。worker 决定每个工具及其参数，可在支持的模型工具上启用听评，并读取工具结果、MOSS-Audio 的观察与 Qwen 的判断。worker 根据证据修正，回传文字、选中的新音频或失败原因。router 采用结果后，在根工程中检查导出并决定完成或停止。终端的 `/fork` 用于复制已保存的工程及对话。

这两个配置只调整工具和模型范围。

```bash
./run --config config/profiles/speech.json chat
./run --config config/profiles/all-audio.json chat
```

## 验证

测试使用真实 dsh 和本地模拟 API，检查工具注册、调用和完整会话保存，不消耗云 API 配额。先安装，在项目根目录执行：

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pytest -q tests/test_loop_bundle.py tests/test_loop_sessions.py tests/test_loop_task_context.py
```

测试读取所选安装记录，自定义 runtime 与默认目录采用相同验证。缺安装会报错，不静默跳过。

`tests/test_multi_session_projects.py` 实际启动一个官方 DSH 进程，让两个独立 root session 并发编辑各自工程：A 的音频工具等待时，B 完成编辑、导出和提交；后续轮次继续检查工程、原始输入、输出、历史、事件、工具身份与报告隔离。

完整自动检查和四模型真实推理的运行方法、输出及检查范围见 [模型与会话验证](model-validation.md)。
