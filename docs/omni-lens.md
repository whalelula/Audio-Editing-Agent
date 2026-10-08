# omni-lens

omni-lens 是 dsh 的音频理解插件。启动任务时不自动听音频，LLM 根据工具说明和 当前配置的 skill 决定调用。插件只观察，不生成音频、不改变 AudioClip。

## 观察工具

| 工具 | 必需输入 | 可选输入 | 结果 |
| --- | --- | --- | --- |
| `omni_listen` | `question`，以及 `sample_id` / `render_id` 二选一 | `start_seconds` / `end_seconds` | 回答、分窗结果、实际观察范围、模型信息 |
| `omni_transcribe` | `sample_id` / `render_id` 二选一 | `start_seconds` / `end_seconds` | 原语言转录、实际观察范围、模型信息 |
| `omni_review` | `criteria`，以及 `sample_id` / `render_id` 二选一 | 观察范围、参考 ID 和独立参考范围 | 状态、依据、修改建议和评审 ID |
| `omni_measure` | `sample_id` / `render_id` 二选一 | 观察范围、参考 ID 和独立参考范围 | 时长、采样峰值、RMS；有参考时返回增益拟合和残差 |
| `omni_beats` | `sample_id` / `render_id` 二选一 | 无 | 完整音频的拍点、强拍和中位 BPM 估计；配置本地模型后才可用 |

局部观察使用原始素材的秒数，不创建新素材。`observed` 返回实际取样范围；分窗时间也转换为原始素材坐标。参考范围使用 `reference_start_seconds` / `reference_end_seconds`，不自动沿用待评音频的范围。局部转录与全文缓存分开，不影响 AuK 使用的全文转录。

`omni_measure` 不调用 Qwen。参考比较以两个所选片段的起始样本对齐，不进行语义或时间校准；增益拟合和残差不能代替内容质量判断。采样峰值不是 true peak，RMS 不是 LUFS。

`omni_beats` 使用 BeatThis 的本地权重，在可终止的 CPU 子进程中按需运行，不启动常驻 GPU 服务。短片段、弱节奏和起拍可能造成歧义，模型估计不是标注真值。配置示例（路径应改为已有环境和权重）：

```json
{"beats": {"python": "/path/to/beat-env/bin/python", "checkpoint": "/path/to/beat_this-final0.ckpt", "timeout_seconds": 120}}
```

该工具不会自动安装依赖或下载权重。

输入必须是当前工程中的 ID，不接受任意文件路径。原始输入、分离后的 target/residual、编辑输出、历史导出都可用于问答和自由评审。评审不判断该音频是否可作为当前交付；完成工具在指定导出时检查它是否匹配当前播放。

每次问答和评审都实际调用 Qwen；结果保存在本轮 `observations` / `reviews` 中，旧结论不会被删除。转录按本轮不可变音频 ID 缓存，AuK 内部 PE 使用同一缓存。AuK 编辑或参考声音生成仍会自动获取缺失的转录，纯文本 TTS 不需要。

## 工具能力与行为指导

工具不要求“先分析再编辑”，也没有 `correction` 参数。LLM 可以重复生成、调整指令或继续编辑已有候选；统一音频 skills 要求任务针对性分析、采用生成或编辑候选前验证目标和保留内容，以及重组后验证实际交付音频。纯数值调整核对参数和输出峰值，不机械增加转录。规则由 skill 指导，不作为结束工具中的质量门槛。

配置 `limits.max_tool_calls` 与 `limits.max_engine_calls` 限制音频工具和引擎调用量，默认分别为 60 和 15；每轮重新计数。一次 SAM 内部候选搜索算一次引擎调用。主 Agent 与子 Agent 共用本轮音频预算；官方 skill、todo、委派工具本身不占音频预算，任务总时限仍生效。

评审标准由调用者显式提供；只问“是否更清晰”不能代表整个用户任务。完整验证应说明目标和保留项，并提供相应参考。返回 `pass`、`fail`、`uncertain` 或 `judge_error`。不再支持 purpose 参数；历史记录仍可读取。`workflow_finish` 不代替 LLM 评审。

显式完成任务后，任务为 `completed`，CLI 返回退出码 0，交互会话保存本轮播放修改。评审结论与完成状态分开，不作为保存门槛；未评审时报告中的 `review` 为 null。评审失败不会锁住后续编辑。不要把完成导出解释为质量已验证，也不要把评审器本身的不确定或出错解释为确定的音频缺陷。

## 事件计数与评审限制

Qwen 对密集敲击等重复声音的精确计数可能漏计，也可能在输入与输出的事件数量明显不同时仍返回 `pass`。要求分别报告双方计数有助于核对依据，但不能保证计数准确；对已有样本的分段和辅助图像实验也未得到可靠的精确计数。

涉及“次数不变”“每次事件都保留”等要求时，不应仅凭 Qwen 的 `pass` 判定满足要求。应核对双方事件及其时间位置；缺少足够证据时保留不确定结论。本项目目前没有可保证事件精确计数的自动检测工具，`omni_measure` 和 `omni_beats` 也不能替代这一检查。

## 配置和记录

沿用 `qwen.provider`，默认 `remote`，可显式选择 `cloud`。远端和 Qwen-MM-Plugins 云端请求共用工具接口，不自动切换服务。连接、密钥、超时配置见 [Qwen 配置](qwen.md)。

运行启动只检查 DeepSeek 凭据，不预先检查 Qwen 连通性或读取云端 Qwen 密钥。实际调用 omni-lens 或 AuK 自动转录时才需要 Qwen；`doctor` 仍可主动检查远端服务。

单次远端上传上限为 60 秒。长音频问答、转录和普通比较完整分窗；A/B 比较把两段音频及静音间隔一起计入上限。TTS 全文完整性与声音参考无法在预算内完整判断时返回不确定，不假装已验证。

当前工具接口只接收音频，不接收视频或图片，也不部署本地 Qwen 权重。

评审不再根据操作来源自动推断生成类型或参考。主 Agent 根据任务明确选取参考；需要多个参考时分别验证对应要求。证据只有在对象一致、范围覆盖、问题相关且可追溯时才可复用。输入观察不能证明新输出满足要求；同一素材的内容事实也不能证明改动后的播放音量正确。

## 可选音乐工具

共享代码还提供 `omni_music_transcribe`、`omni_music_analyze` 和 MIDI/波形数值工具；默认配置不开放它们。启用方式、输出含义和局限见[音乐分析](music-analysis.md)。这些工具不改变主分支原有 `omni_review` 及完成报告接口。
