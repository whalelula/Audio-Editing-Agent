# 音频编辑的角色与技能

默认配置、`speech` 和 `all-audio` 都使用相同的 DeepSeek router 与 DeepSeek worker。worker 可在支持的模型工具上启用前后听评。MOSS-Audio 和 Qwen3-Omni 听同一音频区间，Qwen 根据 MOSS 听评原文和任务要求决定动作。听感冲突时以 MOSS 原文为准。SAM 直接执行，由 SAM Judge 和 CLAP 选优。安装包依据[角色清单](../dsh_plugins/cordis.patch.yml)读取 [router](../dsh_plugins/roles/router) 和 [worker](../dsh_plugins/roles/worker) 各自的身份说明和技能。`speech` 选择 SAM 和 AuK。

| 角色 | 技能 | 何时使用 |
| --- | --- | --- |
| router | `using-sound-editing-superpowers` | 理解请求和当前工程，决定下一步由哪个角色执行 |
| router | `planning-sound-edits` | 确认修改对象、保留项和验收依据，在根工程用 Python 编排已采用素材 |
| router | `delegating-audio-work` | 一次委派完成相关的听音、转录或模型编辑 |
| router | `finishing-sound-editing` | 核对当前结果并完成或停止根任务 |
| worker | `operating-audio-worker` | 理解委派，在同一会话内决定工具及参数、读取原始结果和按需取得的听评意见，向 router 返回结果 |
| worker | `using-listener-expert` | 根据任务选择模型自带听评、独立听评或数值验证 |
| worker | `describing-audio` | 依据 MOSS-Audio 的观察与 Qwen 的分析描述指定音源 |
| worker | `transcribing-speech` | 调用 MOSS-Transcribe-Diarize，按同一音源核对结果 |
| worker | `generating-audio` | 根据要求和参考素材生成候选 |
| worker | `editing-audio` | 编辑素材，在私有工程内编排并渲染候选 |
| worker | `reviewing-audio` | 根据 MOSS-Audio 的听音依据与 Qwen 的判断纠错，再检查结果 |

这些是可以组合的方法。一次明确的音量调整只需要简短计划、播放修改和数值验证；涉及改词及背景保留时，则可能需要转录、分离、候选评阅和重新编排。发现新问题时允许返回分析或修改计划。

worker 从[生成索引](../dsh_plugins/roles/worker/generating-audio.md)或[编辑索引](../dsh_plugins/roles/worker/editing-audio.md)按任务读取下层专题，共 16 页。多附件任务依据原始编号映射传递各素材的身份。听评影响切点且两份证据有分歧时，worker 按候选区间逐段复听。后评独立检查本次候选，正式转录直接执行。

## 编辑语音

先明确目标音源及要保留的声音。例如替换一句台词时，可用 SAM 得到目标语音和剩余声音，将修改后的语音放回原环境中。worker 将选定素材交回 router，后者检查最终播放列表的时序、音量和导出结果。

## 共同约定

- 运行中不向人提问。风格要求可以作克制的解释并记录假设；具体台词、目标说话人等关键事实仍无法确认时停止。
- 在修改前明确目标、保留内容、硬性条件、软目标和验证方式，使用现有 `todo_write` 更新计划。
- 模型及 Python 波形处理可产生新的 AudioSample。调整片段播放属性时，DeepSeek 在 `run_python` 中修改当前工程的 AudioClip 和 Playlist。
- 默认评估一个候选，再依据证据决定是否增加候选或修正。没有统一的修正次数，也不因尚有预算而无依据重试。
- 检查“是否改对”和“声音是否符合要求”。证据必须对应实际素材或当前导出；词句正确不等于音色、背景和接缝都正确。
- 硬性条件失败时不能宣称成功。软目标改善有限可以如实交付；没有改善时明确说明。
- DeepSeek worker 回传结论、选中的素材或具体失败原因。router 决定如何采用结果并控制根工程的最终交付。
- 播放变化后导出当前 Playlist 再完成；纯分析、无修改或明确的独立素材交付可以不导出 Playlist。

各自的身份说明与技能正文由角色插件加入对应模型的上下文。router 还可以用官方 `skill` 工具读取自己的专项技能。历史观察仅在素材、问题和覆盖范围仍适用时复用。

## 方法参考

- [Superpowers](https://github.com/obra/superpowers)：按职责拆分、明确触发条件、证据驱动的评阅和完成检查。音频运行中没有人工审批步骤。
- [FFmpeg skill](https://github.com/kajisho5/ffmpeg-skill)：处理前理解输入、处理后检查实际产物；不套用其固定流程或默认响度目标。
- [ElevenLabs skills](https://github.com/elevenlabs/skills)：生成文本、声音参考和上下文的区别，以及对生成结果的能力限制。实际生成仍使用本项目工具。

## 验证范围

`tests/test_loop_sessions.py` 使用真实 DSH 与模拟模型回复，检查角色技能、工具可见范围、委派回报和私有工程隔离。上下文压缩后的规则恢复见 `tests/test_loop_task_context.py`。

模型推理与服务生命周期的检查方法见 [模型与会话验证](model-validation.md)。完整编辑任务还需要使用正式 CLI/chat 核对用户目标和保留要求，保留会话、计划、工具记录、候选、导出和完成报告。数值规则检查、模型评审结论和实际听感应分别判断；Qwen 的评审限制见 [Qwen 感知说明](qwen.md)。
