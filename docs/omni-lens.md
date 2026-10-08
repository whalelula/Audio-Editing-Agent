# omni-lens

omni-lens 提供按需音频观察与音乐分析。DSH 选择工具，根据事实和数值证据说明结论；插件不生成音频、不改变播放，也不判定任务成功。

## 工具

| 工具 | 输入与范围 | 返回 |
| --- | --- | --- |
| `omni_listen` | 一个 sample/render、具体问题、可选原素材秒数范围 | Qwen 回答、分窗、实际范围、模型与 observation_id |
| `omni_transcribe` | 一个 sample/render、可选范围 | 原语言语音转录、实际范围；局部与全文缓存分开 |
| `omni_compare` | A 与 B 的 ID、同一中性问题、各自独立范围 | 分别调用 Qwen 得到 A、B 观察；无合并判决 |
| `omni_measure` | 一个 sample/render，可选参考及独立范围 | 时长、采样峰值、RMS；有参考时增益拟合与残差 |
| `omni_beats` | 一个完整 sample/render；需配置 BeatThis | 拍点、强拍、BPM 估计 |
| `omni_music_transcribe` | 一个 sample/render、可选范围与 instrument groups；最多 30 秒 | MuScriptor 音符估计；完整结果登记不可变 MIDI |
| `omni_music_analyze` | A 与可选 B、中性音乐问题、各自独立范围；每侧最多 30 秒 | MOSS 原生有序 A/B 观察、生成状态、范围与来源 |
| `dsp_midi_summary` / `dsp_midi_query` | 已登记的 midi_id；查询分页每页最多 500 | 有界统计或与所选范围重叠的音符估计 |
| `dsp_midi_compare` | 两个 midi_id、明确起音/结束容差 | 匹配/未匹配音符、乐器差异与比较参数 |
| `dsp_transients` / `dsp_envelope` | 一个 sample/render、可选范围 | 能量/频谱瞬态候选；RMS 包络、到峰时间、有界衰减 |

工具仅接受当前工程的 ID，不接受任意文件路径。仅启用对应模型后才开放 MuScriptor/MOSS 工具；默认及 all-audio 不启用这两个模型。`music-perception` profile 只开放音乐模型、数值分析、检查/渲染与完成工具，默认不开放 Qwen 问答或 `omni_compare`。需要 Qwen 独立比较时在本机配置中显式加入相应工具。

```bash
./scripts/setup_env.sh --models muscriptor moss_music --config /path/to/local.json
./run --config config/profiles/music-perception.json chat
```

先填写本机环境、权重与设备；安装不下载权重。[模型说明](../speech_agent/models/README.md)和 [MOSS 安装说明](moss-music.md)提供参数。

## 事实、估计与比较

先问实际可观察的内容，再由 DSH 对照任务要求。模型问题不得包含预期数量、已知删音/移调结果或希望得到的结论。Qwen 比较对两侧分别询问同一问题；MOSS 原生 `audio_data=[A,B]` 保留顺序，但描述及 A/B 归属仍可能错误。不同方法的冲突必须披露，不能挑选有利答案或反复询问至得到肯定。

MIDI 音符数是模型转录估计，能量/频谱瞬态数是检测候选数，均不是准确的声学事件计数。瞬态可能分裂、合并或漏掉事件。音色相近不能证明节奏、音符或事件完整保留。空转录也可能是漏检，不能推断静音。`dsp_envelope` 的到峰时间不是物理起音时间，有界/被截断的衰减不是 RT60。采样峰值不是 true peak，RMS 不是 LUFS。

MIDI 比较以各自观察范围的起点为零，按准确 pitch 与一对一时间容差匹配，不自动对齐、移调或拉伸。offset 容差为绝对秒数与参考音符时长比例的较大值，鼓音及合成/被截断结束时间不参与 offset 匹配门槛。匹配差异可能来自真实编辑或转录误差，需要结合其他证据解释。`end_estimated` 标识合成或裁边结束；乐器标签也可能错误。SMF 中 velocity/tempo 为占位值，不是预测结果。

`omni_measure` 不调用语言模型。参考片段按所选起始样本对齐，不搜索语义对齐或时间位移；gain 拟合及残差仅描述波形差异。BeatThis 使用本地权重、可终止的 CPU 进程，不增加常驻 GPU 服务。短片段、弱节奏、起拍和变速可能造成歧义。

```json
{"beats": {"python": "/path/to/beat-env/bin/python", "checkpoint": "/path/to/beat_this-final0.ckpt", "timeout_seconds": 120}}
```

工具不自动安装依赖或下载权重。

## 时间、来源与保存

`start_seconds` / `end_seconds` 使用输入对象的原素材秒数，`observed` 保存实际帧范围与覆盖；B 使用 `reference_start_seconds` / `reference_end_seconds` 独立选择。局部观察不产生编辑素材，也不能证明范围外内容。

MIDI、BeatThis、DSP 返回的时间已经换算为 source seconds，不可再次加 offset。MOSS 回答内的时间仍为各自 excerpt seconds；报告原素材时间时使用对应输入的 `source_offset_seconds` 加一次。安排播放时还需按 Clip 的 source_offset、position 与 playback_rate 换算。

MuScriptor/MOSS 拒绝超过 30 秒的每个输入，不默默截尾。部分生成必须披露 `completion_status` 与覆盖范围；MuScriptor 部分结果不登记完整 MIDI。完整 MIDI 只绑定一个 sample_id/render_id 和源帧范围，不支持外部 MIDI 导入、编辑或重合成。音频发生变化后须重新分析，不能把旧 MIDI 绑定到新输出。

完整音乐结果按音频身份、范围、参数、模型配置与来源缓存，缓存命中不增加引擎调用；它重复原有证据，不构成独立印证。完整观察和 MIDI 在取消、复制、重新打开后保留。普通 Qwen 听音每次请求实际推理；语音转录与 AuK PE 共用本轮缓存。AuK 缺少转录时仍会自动转录，纯文本 TTS 不需要。

## 完成与预算

`workflow_finish(summary, render_id?, evidence_ids?)` 接受已登记 observation IDs，并在有 render 时检查当前播放快照。DSH 在 summary 中说明变化、依据、估计、冲突和限制；程序不增加自动质量门槛，不从观察自动推断成功。`completed` 与 CLI 退出码 0 表示显式完成，不等于声音质量保证。服务错误、部分生成或模型不确定也不能被描述成确定的音频缺陷。

默认每轮最多 60 次音频工具调用、6 次引擎调用。音乐真实模型调用占引擎预算，缓存和 CPU 测量不占；主 Agent 与子 Agent 共用音频预算。官方 skill/todo/委派本身不占音频预算，任务总时限仍适用。重复编辑或修正由证据决定，无固定修正次数。

旧 `omni_review`、review_id/reviews、pass/fail/judge_error 评审链已删除，无兼容别名或工程迁移。SAM 内部候选排序使用的 Judge 保留，与任务质量判断无关。历史诊断保留当时结果，应按对应版本解读。

Qwen 连接与超时见 [Qwen 配置](qwen.md)；真实能力、显存和已知错误见 [音乐分析验证](music-perception-validation.md)。
