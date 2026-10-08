# 音乐分析与 MIDI

MuScriptor 将选定音频转为估计音符，MOSS-Music 回答音乐事实问题。每个模型输入最多 30 秒，A/B 独立检查时长；更长音频需明确指定源范围。两者均不生成音频、不使用 PE。模型来源和安装要求见[模型说明](../speech_agent/models/README.md)及 [MOSS](moss-music.md)。

启用时需同时配置 `model_services.enabled` 和插件 `tools`：两个模型名是 `muscriptor`、`moss_music`，对应 `omni_music_transcribe`、`omni_music_analyze`。新模型默认值不自动启用；分支的实际默认选择见[分支约定](branch-sync.md)。按当前配置检查权重、源码及独立环境，不能仅增加工具名称就认为模型已就绪。

完整转写登记绑定原素材或导出及其分析范围的不可变 MIDI；部分结果只登记观察。项目 version 6 的 `midi_assets` 保存来源、模型、参数、摘要及相对文件路径；音符 JSON 和标准 MIDI 位于 `midi/`。旧项目不自动迁移。重新打开、复制项目及取消一轮编辑后，已完整登记的 MIDI 保留。

`dsp_midi_summary` 返回摘要；`dsp_midi_query` 按重叠时间范围分页查询，每页最多 500 条；`dsp_midi_compare` 比较估计音符。比较按各自选段起点计算，要求相同音高，采用明确的起止容差，不自动对齐、移调或变速。鼓音符和标记为人工或截断结束时间的音符不参与结束时间判定。

`dsp_transients` 返回能量和频谱两种候选检测；`dsp_envelope` 测量 RMS 包络、到达峰值时间和受限衰减。它们与模型估计可以共同支持推断，但应保留各自的含义、覆盖范围和不确定性。空转写也可能是漏检。

MIDI、节拍及 DSP 时间已是原素材秒数；MOSS 回答中的时间仍相对每侧输入片段，需要对应 offset 换算一次。播放位置另按 Clip 的 source offset、rate 和 position 转换。

MIDI 目前不支持导入、编辑或重新合成。导出文件的 120 BPM 和力度 100 是占位值；鼓音符采用最多 50ms 的人工时长，不代表实际演奏力度、速度或持续时间。改变音频后需要重新分析；缓存复用不构成新的独立证据。

真实模型测试只说明所测条件下的表现，不保证乐器、音符、事件或 A/B 描述准确。临时实验报告、容量测量与日志保存在本机 `.runtime`，不作为通用使用指南的一部分。
