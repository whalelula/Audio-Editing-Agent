# Speech 的多技能协作

默认配置和 `speech` profile 使用 `skills/sound_editing_superpowers/`。入口为 `using-sound-editing-superpowers`，由 dsh 每轮显式加载；其余技能由 agent 根据当前需要调用。原来的单文件 speech skill 已替换。

## 职责

| 技能 | 何时需要 |
|---|---|
| using-sound-editing-superpowers | 开始请求、恢复上下文、选择当前需要的方法 |
| analyzing-speech | 理解编辑对象、台词、声音特征和未知信息 |
| planning-sound-edits | 修改前制定计划，或依据新证据调整计划 |
| preparing-speech-assets | 通过模型或 DSP 制作候选素材 |
| arranging-audio-clips | 采用素材、修改播放属性、安排时间 |
| reviewing-speech | 判断编辑要求、保留内容及声音质量 |
| correcting-sound-edits | 根据具体失败原因决定修正或停止 |
| finishing-sound-editing | 检查实际结果，导出并明确完成或停止 |

这些是可以组合的方法。一次明确的音量调整只需要简短计划、播放修改和数值验证；涉及改词及背景保留时，则可能需要转录、分离、候选评阅和重新编排。发现新问题时允许返回分析或修改计划。

## 共同约定

- 运行中不向人提问。风格要求可以作克制的解释并记录假设；具体台词、目标说话人等关键事实仍无法确认时停止。
- 在修改前明确目标、保留内容、硬性条件、软目标和验证方式，使用现有 `todo_write` 更新计划。
- 模型和 DSP 产生不可变的 AudioSample；Playing 修改 AudioClip 及 Playlist。只改变播放形式时优先使用 Playing。
- 默认评估一个候选，再依据证据决定是否增加候选或修正。没有统一的修正次数，也不因尚有预算而无依据重试。
- 检查“是否改对”和“声音是否符合要求”。证据必须对应实际素材或当前导出；词句正确不等于音色、背景和接缝都正确。
- 硬性条件失败时不能宣称成功。软目标改善有限可以如实交付；没有改善时明确说明。
- 复杂任务可以委派独立分析或评阅。子 agent 返回发现和证据；主 agent 决定采用结果、修改播放和结束请求。
- 播放变化后导出当前 Playlist 再完成；纯分析、无修改或明确的独立素材交付可以不导出 Playlist。

技能通过官方 `skill` 工具加载，不依赖 Shell 或任意文件读取。上下文压缩后，现有接入会恢复当前任务及入口规则；需要的专项规则可重新加载。历史观察仅在素材、问题和覆盖范围仍适用时复用。

## 方法参考

- [Superpowers](https://github.com/obra/superpowers)：按职责拆分、明确触发条件、证据驱动的评阅和完成检查。音频运行中没有人工审批步骤。
- [FFmpeg skill](https://github.com/kajisho5/ffmpeg-skill)：处理前理解输入、处理后检查实际产物；不套用其固定流程或默认响度目标。
- [ElevenLabs skills](https://github.com/elevenlabs/skills)：生成文本、声音参考和上下文的区别，以及对生成结果的能力限制。实际生成仍使用本项目工具。

## 验证范围

`tests/test_sound_skills.py` 使用真实 dsh，模拟外部 LLM，检查技能发现、按需加载、子 agent 权限和压缩后的重新加载。它不证明模型的自主编辑判断或音频质量。

真实验收通过正式 CLI 执行音量调整、改词、TTS、背景处理和组合编辑五类任务。每次保留原生会话、计划、工具记录、候选、导出和完成报告；结果及限制见[验收记录](sound-editing-superpowers-validation.md)。无需创建新的调度器或评测框架。
