# dsh 音频专用运行方式

本项目固定使用官方 `@deepseek-ai/dsh@0.2.0-rc.2` 发布包，对应 commit `639ed015397290b3745d163aafe02ffee4aa3f84`。加载官方编译后的公开导出，保留完整 session-controller、Agent 执行循环、会话日志、skills、todo、前台子 Agent 和上下文压缩；官方源码不作修改。

`./run run` 与 `./run chat` 使用同一个项目内 JSONL 传输插件，由它调用官方 session-controller。Python 管理音频工程与终端输入，不重写原生会话创建、恢复或分叉。没有 Shell、任意文件编辑或人工问答工具。多轮与分叉行为见 [会话说明](sessions.md)。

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
| `dsh.model` | `deepseek-flash` | 主 Agent 和原生子 Agent |
| `dsh.reasoning_effort` | `high` | 推理强度：`off`、`low`、`high`、`max` |
| `dsh.base_url` | `https://api.deepseek.com/anthropic` | DeepSeek Messages 接口 |
| `dsh.api_key_env` | `DEEPSEEK_API_KEY` | 读取主 Agent 凭据，可与 PE 共用 |
| `dsh.max_tokens` | `32768` | 每次模型回复上限 |
| `deepseek.model` | `deepseek-chat` | 保留现有 PE 配置 |
| `deepseek.base_url` | `https://api.deepseek.com` | 保留现有 PE 接口 |

对应主 Agent 环境变量为 `DSH_MODEL`、`DSH_BASE_URL`、`DSH_API_KEY_ENV`、`DSH_MAX_TOKENS`。与其他配置一致，优先级为默认值、环境变量、本机 JSON、显式 `--config`；后者覆盖前者。`api_key_file` 可指定只含 token 的凭据文件。凭据与本次音频服务 token 通过环境传入，不写入 profile、skill 或安全配置记录。

`dsh.reasoning_effort` 通过 JSON 设置，没有对应环境变量；默认配置、本机 JSON、显式 `--config` 依次覆盖。它映射为官方模型连接插件的 `reasoningEffort`，作为主 Agent、原生子 Agent 和历史摘要的共同默认强度，沿用官方继承与覆盖规则。`off` 关闭推理；`low`、`high`、`max` 开启对应强度。不填写时仍使用 `high`，非法值在启动前报错，不另设 `thinking` 开关。例如在 `config/local.json` 的 `dsh` 中设置 `"reasoning_effort": "max"`。修改后需重新启动 run 或退出并重新启动 chat，音频模型服务无需重启；已有会话记录不会被改写。

`dsh` 还提供 `runtime_dir`、`timeout_seconds`、`tool_timeout_seconds`、`persona_file` 和 `compaction` 参数；默认单个音频工具 2500 秒，总任务 7200 秒。官方 token-meter 和 compaction-basic 在两种入口均启用。长对话需要压缩时由官方机制整理历史；当前音频工程事实、任务要求及权限仍由项目插件提供，工程状态不从压缩摘要恢复。安装记录管理发布包与 Node 路径，用户模型配置不能覆盖这些路径。

单次任务的完整日志位于输出工程 `.dsh/sessions/`；交互会话使用会话库共享的 `dsh-sessions/`，每个原生 ID 有独立日志。stdout 进度不能代替完整记录。每次进程启动使用独立 profile。交互模式的会话共用同一 dsh 进程和后端地址；切换会话仅切换当前工程及原生会话绑定，保留其他会话的历史。

两个入口都直接向 dsh 提交用户请求与工程信息，不先调用 Qwen。speech skill 要求新输入先形成声音概览，再按任务选择转录和比较；工具返回值进入后续 LLM 对话。交互模式在同一音频工程的多轮间复用 dsh 进程。

## 插件与权限

音频插件为 separation、editing、generation、dsp、playing、omni-lens。dsp 提供 `dsp_apply`，把裁切、增益、速度和音高变化固定到新素材，不修改 Playlist；playing 提供片段操作和 `mixing_render`，支持素材起点与终点。独立 workflow 插件提供 `workflow_finish` 和 `workflow_stop`；三个模型能力插件分别提供对应的 SAM、AuK、Stable Audio 和 ACE-Step 工具；omni-lens 提供听音、转录、独立 A/B 观察及可选音乐分析。每个插件只注册配置允许且归属自己的工具。两种入口只等待实际启用的插件；没有可用工具的插件不会加载。

默认、speech 和 all-audio 配置均启用 DSP。设置 `plugins.dsp.enabled=false` 可隐藏并禁止其公开工具，Playing 的底层处理不受影响。DSP 不依赖模型服务，只消耗普通音频工具调用额度。子 Agent 可生成 DSP 候选，不能修改 Playing。

工具通过仅监听本机的 Python 服务调用，携带本次运行的授权 token。模型只能使用已有项目资产 ID，不能访问任意文件。主 Agent 独占播放修改和任务结束权限，子 Agent 只能分析、评审或产生候选资产。

`dsh.subagents.max_parallel` 默认 2，允许前台子任务并行；主 Agent 等待返回后继续。Python 音频调用仍由工程锁串行执行。音频问答与独立比较按显式调用执行，转录与 AuK 共用缓存。`workflow_stop(reason)` 属于 workflow 插件，用于任务关键信息不足时以 `uncertain` 结束；停止后禁止进一步修改或导出，收尾保留停止报告且不生成 `output.wav`。

## 提示与官方 skills

| 内容 | 提供方式 |
| --- | --- |
| Harness 身份、音频 Agent 身份、模型和工作目录 | 官方 system-prompt |
| 启用插件的说明 | `systemPrompt.section()`，进入 system |
| 插件运行上下文 | `systemPrompt.context()`，由官方机制放入 user 上下文 |
| 技能目录、显式调用的核心 skill 正文 | 官方 skill、skill-filesystem、tool-skill，进入 user message |
| 按需调用 `skill` 获取的正文 | tool message |
| 工具名称、参数和描述 | 原生请求的独立 `tools` 字段 |
| 用户指令与本轮工程事实 | user message，不再复制流程规则 |

`skills.core` 默认 `using-sound-editing-superpowers`，`skills.directories` 默认 `["../skills/sound_editing_superpowers"]`。每轮入口添加官方 `/<技能名>` 调用；技能必须存在、可读取且允许 `user-invocable`，否则在首次模型请求前报错。只加载配置的技能目录，不自动发现个人技能目录。核心正文每轮显式加载，其他技能可由 LLM 按需调用。三模态的十二个技能及分工见 [多技能协作说明](sound-editing-superpowers.md)。目录扫描支持每个直属子目录中的 `SKILL.md`；技能名使用小写字母、数字和连字符。

同一个 Agent 根据 skill 规划和执行。官方 `todo_write` 使用 `todos: [{content, status}]`，状态为 `pending`、`in_progress`、`completed`，每次替换完整列表，最多一个进行中步骤。`run` 和 `chat` 都在终端实时显示更新；`run` 将进度写到 stderr，stdout 保持为最终 JSON 报告。原生会话保存计划历史，恢复和分叉会保留。新一轮开始时重置当前计划。todo 只记录计划，不强制音频操作顺序。

两个入口都只保留明确完成的播放修改。未完成、停止、报错或取消时恢复任务前的播放列表，候选音频仍保留。单次 `run` 的最终报告和成功输出仍位于工程根目录，恢复记录位于 `turns/`。

## 项目 JSON 与外置描述

所有开关仍在项目 JSON 中配置，底层转换为官方插件参数。`config/profiles/speech.json` 只开放 SAM/AuK；默认配置及 `all-audio.json` 开放四个模型。所有配置使用同一协作技能体系；本机配置保存路径、设备和凭据。例如只开放 ACE-Step 编辑，并关闭分离和音频分析：

```json
{
  "model_services": {"enabled": ["ace_step"]},
  "skills": {"core": "using-sound-editing-superpowers", "directories": ["../skills/sound_editing_superpowers"]},
  "dsh": {"persona_file": "../resources/prompts/persona.md"},
  "plugins": {
    "editing": {
      "enabled": true,
      "tools": ["ACEStep-edit-tool"],
      "system_file": "../resources/prompts/plugins/editing/system.md",
      "tools_file": "../resources/prompts/plugins/editing/tools.json"
    },
    "separation": {"enabled": false},
    "generation": {"enabled": false},
    "omni-lens": {"enabled": false}
  }
}
```

默认配置与 all-audio 开放全部模型工具及独立任务控制；speech 配置限制为语音相关模型。对象字段逐项覆盖；`tools` 数组整体替换，`[]` 表示不开放工具。最终目录取插件开关、工具列表和模型开关共同允许的部分；HTTP 目录、后端调用检查和 dsh 注册使用相同选择规则。禁用模型后，其默认工具正常隐藏。`run/chat` 必须保留 workflow 的 `workflow_finish`、`workflow_stop`，缺失时启动前报错。

| 要修改的内容 | 默认文件 |
| --- | --- |
| Agent 身份说明 | `resources/prompts/persona.md` |
| 某个插件的 system 说明 | `resources/prompts/plugins/<插件名>/system.md` |
| 工具及参数描述 | `resources/prompts/plugins/<插件名>/tools.json` |
| 三模态分析、模型选择、编辑和验证规则 | `skills/sound_editing_superpowers/` |
| 子 Agent 身份与职责 | `resources/prompts/subagent-persona.md` |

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

关闭 omni-lens 仅隐藏其公开工具，不关闭 AuK 内部所需的转录。Qwen 仍按实际调用连接，任务启动不新增强制听音或联网检查。

## 完成条件

Agent 显式调用 `workflow_finish(summary, render_id?, evidence_ids?)` 后，任务状态为 `completed`；可引用已登记 observation IDs。结束工具验证引用和当前导出身份，不渲染、不自动判定质量。speech skill 要求成功修改音频后导出；分析或无需修改的任务允许只提供 summary。仅结束对话而未明确完成，状态为 `incomplete`。旧导出不能完成已变化的 Playlist。仅 `completed` 表示任务完成，模型观察不作为自动任务判决。

## 原生子 Agent

`subagent` 使用新上下文，`subagent_fork` 继承已完成轮次；两者均使用同一模型、最多一级委派。主 Agent 生成具体 prompt，显式提供本轮要求、资产 ID、保留项、已有证据、问题和返回格式。fork 不包含当前未完成轮次。子 Agent 的原生工具过滤禁止修改 Playing、导出和结束主任务；可调用启用的模型工具生成候选。后台执行关闭，取消会等待子任务停止，终端分别显示主计划、子计划和子任务状态。

配置 `dsh.subagents.enabled=false` 可关闭委派；`persona_file` 可替换通用子任务身份说明。任务仍自动规划并执行，不使用需要人工批准退出的 Plan Mode。终端 `/fork` 是复制工程和会话后切换分支，与模型委派工具 `subagent_fork` 不同。

```bash
./run --config config/profiles/speech.json chat
./run --config config/profiles/all-audio.json chat
```

## 验证

测试使用真实 dsh 和本地模拟 API，检查工具注册、调用和完整会话保存，不消耗云 API 配额。先安装，在项目根目录执行：

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pytest -q tests/test_dsh_launch.py tests/test_dsh_runtime.py tests/test_conversation.py tests/test_native_sessions.py
```

测试读取所选安装记录，自定义 runtime 与默认目录采用相同验证。缺安装会报错，不静默跳过。

共享会话和模型加载的验证范围及本机证据见 [共享运行验证](shared-harness-validation.md)。历史云端调用与模型推理结果见 [DSH RC2 验证记录](dsh-rc2-validation.md)。
