# Speech、sound、music 的多技能协作

默认、`all-audio` 和 `speech` 配置统一使用 `skills/sound_editing_superpowers/`。入口为 `using-sound-editing-superpowers`，由 dsh 每轮显式加载；其余技能按需调用。默认及 all-audio 开放三类生成编辑模型和 SAM；speech 限制为 AuK/SAM。原来的单文件 audio skill 已替换，不保留旧技能别名。

## 职责

| 技能 | 何时需要 |
|---|---|
| using-sound-editing-superpowers | 开始请求、恢复上下文、选择当前需要的方法 |
| analyzing-audio | 理解编辑对象、输入角色、声音内容和未知信息 |
| selecting-audio-models | 按目标、操作、限制和保护要求选择工具 |
| working-with-speech | 台词、声音身份、表达、语音修复与 TTS |
| working-with-sound-effects | 环境声、音效、声音事件与材质 |
| working-with-music | 乐器、风格、歌曲、歌词、结构及节拍 |
| planning-sound-edits | 修改前制定计划，或依据新证据调整计划 |
| preparing-audio-assets | 通过模型或 DSP 制作候选素材 |
| arranging-audio-clips | 采用素材、修改播放属性、安排时间 |
| reviewing-audio | 判断编辑要求、保留内容、覆盖范围及声音质量 |
| correcting-sound-edits | 根据具体失败原因决定修正或停止 |
| finishing-sound-editing | 检查实际结果，导出并明确完成或停止 |

这些是可以组合的方法。先请求事实，再由 DSH 对照要求说明结论；已删除旧模型评审判决链，reviewing-audio 仍是主 Agent 的证据检查方法。一次明确的音量调整只需要简短计划、播放修改和数值验证；涉及改词及背景保留时，则可能需要转录、分离、候选评阅和重新编排。发现新问题时允许返回分析或修改计划。

## 模型选择与混合内容

普通语音主要使用 AuK，环境声与音效主要使用 Stable Audio，歌曲及音乐结构主要使用 ACE-Step。纯音乐操作与约束同样适合两个模型时，默认选 ACE-Step；这不是音质排名。ACE 生成至少 10 秒，短于 10 秒的音乐生成可选 Stable；ACE 的编辑没有这个生成下限。模型当前工具说明始终决定实际可调用能力。

选择针对被修改的对象，不能按文件名、MMAE 标签或占比最大的模态直接决定。混合任务分别建立目标和保护内容：例如修改台词可以保留背景 residual；向音乐加入海浪可以独立生成海浪再安排播放，不必重新生成原音乐。歌词不等同普通语音，AuK 当前工具不支持歌唱歌词编辑。

所有模型结果均为新素材。完整编辑结果、新声部、带有区间外原音频的局部结果、target/residual 的采用方式不同；最终组合还需要检查重复内容、时序和平衡。多输入明确哪个是目标、哪个是提供背景的来源；多轮保留已接受的工程，不能每次重建原始输入。

## 共同约定

- 运行中不向人提问。风格要求可以作克制的解释并记录假设；具体台词、目标说话人等关键事实仍无法确认时停止。
- 在修改前明确目标、保留内容、硬性条件、软目标和验证方式，使用现有 `todo_write` 更新计划。
- 模型和 DSP 产生不可变的 AudioSample；Playing 修改 AudioClip 及 Playlist。只改变播放形式时优先使用 Playing。
- 默认评估一个候选，再依据证据决定是否增加候选或修正。没有统一的修正次数，也不因尚有预算而无依据重试。
- 中性提问不得包含预期数量、已知修改或期望结论。Qwen A/B 分别观察，MuScriptor/MOSS 与数值证据可以交叉比较；披露估计冲突、部分生成、实际范围和来源。
- MIDI 音符数、瞬态候选数不是准确声学事件数；音频变化后不能沿用旧 MIDI。音乐模型每侧最多 30 秒，局部结果不能证明整首正确。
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

之前 speech 阶段的五类真实验收记录见[历史验收](sound-editing-superpowers-validation.md)。[三模态验收记录](all-modality-validation.md)使用正式 CLI/chat，覆盖三类模型的生成与编辑、七种模态标签的输入、双输入和连续多轮；每次保留原生会话、计划、工具记录、候选、导出和完成报告。核心任务的实际成功、挑战任务的能力限制和仅规则检查的通过分别记录，不能互相替代。

可选音乐模型与 DSP 证据的使用见 [omni-lens](omni-lens.md)，已知错误与实际显存验证见 [音乐分析验证](music-perception-validation.md)。`workflow_finish` 可引用已登记 evidence_ids，但不自动判定质量。
