# 音乐分析与 MIDI

MuScriptor 将选定音频转为估计音符，MOSS-Music 回答音乐事实问题。每个模型输入最多 30 秒，A/B 独立检查时长；更长音频需明确指定源范围。两者均不生成音频、不使用 PE。模型来源和安装要求见[模型说明](../speech_agent/models/README.md)及 [MOSS](moss-music.md)。

MuScriptor、MOSS-Music 和 BeatThis 供独立 Python 程序调用。DSH 工程工具中已移除这三项入口。本地使用 MuScriptor 或 MOSS-Music 时，按[安装说明](installation.md#可选音乐分析模型)准备所需模型并启动服务。以下两行分别演示两个已启动服务的调用，`engines` 是使用同一配置创建的 `EngineManager`，`excerpt_path` 是已截取的音频文件。

```python
notes = engines.music_transcribe(excerpt_path, output_dir)
answer = engines.music_analyze(excerpt_path, question, output_dir, reference_path=None)
```

独立程序也可用 `speech_agent.perception.beats.BoundedBeatPerception({"python": beat_python, "checkpoint": checkpoint})` 创建 BeatThis 客户端，调用其 `analyze(audio_path)` 获取拍点、强拍和估计速度，使用后调用 `close()`。推理使用本地权重和安装了 BeatThis 的 CPU Python 环境。

模型客户端返回分析结果和运行记录，工程内已登记的 MIDI 继续按原格式读取。项目 version 6 的 `midi_assets` 保存来源、分析范围、参数、摘要及文件路径，音符 JSON 和标准 MIDI 位于 `midi/`。

在 `run_python` 中通过 `project.midi(midi_id)` 取得已登记的估计音符，再使用 `speech_agent.audio.midi` 的 `midi_summary`、`midi_query`、`midi_compare`。查询按重叠范围分页，每页最多 500 条。比较按各自选段起点及规定的起止容差判断相同音高的音符，鼓和截断结束的音符不参与结束时间判定。

数值特征可在 `run_python` 中计算。`speech_agent.perception.features` 的 `transients(data, sample_rate)` 提供能量和频谱两组瞬态候选，`envelope(data, sample_rate)` 返回 RMS 包络等特征。两者使用片段内时间，报告原素材秒数时加回选段起点。模型估计空音符列表也可能是漏检。

已保存的工程 MIDI 时间是原素材秒数。独立调用得到的音符、拍点和音乐问答时间相对各自的输入文件。若输入是截取的片段，换算至原素材时间时应加一次片段起点。播放位置另按 Clip 的 source offset、rate 和 position 转换。

MIDI 目前不支持导入、编辑或重新合成。导出文件的 120 BPM 和力度 100 是占位值；鼓音符采用最多 50ms 的人工时长，不代表实际演奏力度、速度或持续时间。改变音频后需要重新分析。

真实模型测试只说明所测条件下的表现，不保证乐器、音符、事件或 A/B 描述准确。临时实验报告、容量测量与日志保存在本机 `.runtime`，不作为通用使用指南的一部分。
