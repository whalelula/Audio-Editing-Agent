# ACE-Step 1.5

Generation、Editing、Separation 各提供一个 ACE tool，共用 `ace_step` 服务与 2B Base、1.7B 音乐 LM。服务默认监听本机 18005；源音频和风格参考分别解析为实际路径。所有操作只登记新的 AudioSample。

| Tool | 输入 | 结果 |
|---|---|---|
| `ACEStep-generate-tool` | instruction、target_duration（10–600 秒）；可选 lyrics、instrumental、bpm、keyscale、timesignature、vocal_language、reference_sample_id、seed | 新音乐或歌曲资产 |
| `ACEStep-edit-tool` | sample_id、instruction、mode；按模式提供下表参数 | 完整新资产，实际时长写入结果 |
| `ACEStep-separate-tool` | sample_id、instruction、track_name、可选 seed | 单个目标声部，不附 residual |

返回统一包含 `sample_id`、`duration`、`operation`、`metadata`。工具不覆盖输入，不添加播放实例，不改变 Clip 属性。`reference_sample_id` 是风格参考，不是待修改音频。

## 编辑参数

| mode | 参数与含义 |
|---|---|
| cover / cover-nofsq | 可选 strength（0–1，源音频影响）；后者跳过 FSQ 压缩 |
| repaint | start、end：源音频秒数；单个连续区间 |
| lego | track_name；可选 start、end，省略时为全段 |
| complete | track_classes：要补全的声部列表；不是自动向后续写 |
| flow_edit | source_description，必要时 source_lyrics；flow_conditioning 为 text2music、cover 或 cover-nofsq，默认 cover |

Repaint/Lego 的负 start 表示前扩展，end 大于源时长表示后扩展。新资产记录原音频在输出中的起点，由 DeepSeek 用 `run_python` 设置片段位置。扩展后的总时长不能超过 600 秒。

全段 Lego 生成指定声部；局部 Lego 的区间外包含原音频，不能把它直接当作独立声部与原音频相加。保留官方局部拼接和时间量化，不擅自裁切成请求的精确采样数。可选全局峰值归一化和淡入淡出关闭，避免额外音量变化。

track_name/track_classes 使用官方名称：woodwinds、brass、fx、synth、strings、percussion、keyboard、guitar、bass、drums、backing_vocals、vocals。音乐参数使用官方格式，如 bpm=120、keyscale="C major"、timesignature="4"。

## Prompt Enhancement

专属规则在 `resources/prompts/ace_step_pe.json`，使用配置的 DeepSeek API。增强只组织目标声音和歌词，不改操作、时间和数值控制。明确歌词默认原样保留；要求歌曲但未给歌词时可以创作。修改前的音频描述不能凭空编造，worker 可按需调用 `ask_listener_experts` 取得源音频描述。

音乐 LM 负责官方生成所需的音乐编码，保留此流程；关闭第二轮描述/歌词改写。编辑按官方流程直接使用源音频。资产不保存类别；操作类型、来源与必要生成参数保存到 `operations.jsonl`，内容判断由分析插件提供。

当前固定的官方版本中，单条生成（batch_size=1）的音乐 LM 未使用传入的 seed 来固定音乐信息与编码抽样。seed 会控制后续音频生成，但即使 PE 条件和 seed 相同，也不能保证得到相同波形。LM 最终生成的音乐信息记录在 `metadata.lm_metadata`，与 `metadata.pe.conditions` 中的 PE 条件分开。

## 配置与限制

源码、依赖和权重版本固定；源码路径、权重路径、Python、设备及地址由配置和安装记录提供。已有合格 Conda 环境可以复用，不与 SA3 环境合并。`ace_step.base_dir` 指向原始 Base 下载目录，直接包含 `config.json`、权重和 `silence_latent.pt`；`ace_step.common_dir` 包含完整的 `vae`、`Qwen3-Embedding-0.6B`、`acestep-5Hz-lm-1.7B`。两个字段都支持环境变量和相对于配置文件的路径，示例见[安装说明](installation.md#ace-step-安装)。

模型初始化时在安装记录指定的运行目录 `ace_step/checkpoints` 下自动组合官方需要的目录结构。小型 JSON 和固定上游源码复制，大型权重与公共组件链接；原始下载目录保持不变。相同来源复用，复用时核对权重和公共组件链接的实际目标；来源不符、链接被替换或已有目录损坏则报错并保留。`doctor` 只读检查原始目录，不创建组合目录。`checkpoint_root` 是安装记录提供的内部值，不能在用户配置中指定。

服务启动时加载模型，正常调用复用已加载的权重。取消执行中的请求或推理超时后，模型进程会被终止，后续请求会重新加载。启动和调用均不自动下载权重。run/chat 退出仅停止本次新启动的服务，预先启动的服务可跨任务复用；详见[模型服务](model-services.md)。

```bash
./run models start --engine ace_step
./run models status --engine ace_step
./run models stop --engine ace_step
```

本次不提供训练、LoRA 管理、精确 TTS、声线克隆或批量候选搜索。长输出需要明确观察范围；范围不足时由 DSH 披露尚未验证的要求，不把局部观察解释为全曲正确。
