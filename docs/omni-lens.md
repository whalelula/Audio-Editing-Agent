# Omni Lens 迁移索引

本分支的听音、转录和测量使用以下入口。

| 需要的结果 | 当前用法 |
| --- | --- |
| 定位声音、描述内容、验收候选 | DeepSeek worker 调用 `ask_listener_experts` 请 MOSS-Audio 和 Qwen3-Omni 听同一音频区间。Qwen 结合 MOSS 原文及任务作出判断，听感冲突时以 MOSS 原文为准。 |
| 对话的说话人、时间与文本 | worker 使用 `moss_transcribe` 取得对应音源的 MOSS-Transcribe-Diarize 结果。 |
| 峰值、RMS、参考增益、残差 | 在 `run_python` 中读取波形，按明确的音源、时间范围和单位计算。参考增益拟合需比较对齐且格式相容的样本。 |

听评要注明具体音源及覆盖区间。检查重复事件时，应核对其时间位置并说明分歧。峰值和 RMS 描述采样幅度，响度和语义保留需要各自的依据。

工程示例见[工程 Python](architecture.md#工程中的-run_python)。音源和渲染定位见[音源读取](../speech_agent/perception/project_audio.py)。角色用法见 [Qwen 感知](qwen.md)和[听音与编辑技能](sound-editing-superpowers.md)。
