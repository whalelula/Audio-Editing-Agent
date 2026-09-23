# Speech Editing Agent V1

使用 dsh 决策，SAM-Audio 分离，AuK + PE 编辑语音，可配置的远端 Qwen3-Omni 或 Qwen-MM-Plugins 云端服务理解和评审音频。当前面向一个音频输入、一条 Single 指令；不提供图形界面。

每次任务先由 Qwen 完成初始分析并检查结构，再启动 dsh。DeepSeek 首次输入包含用户指令和音频画像，然后据此规划。画像保留总体 caption，以及各时间窗口中的声源、前后景、重叠、句子／短语级转录、估计时间和不确定信息；声源编号不是音频资产 ID，不跨窗口强行认定同一说话人。结构检查不能保证语义判断完全准确。

初始画像缓存在工程中，`perception_describe` 只读取原始输入的缓存，不会再次调用 Qwen。分离／编辑决策复用画像；AuK 仍对实际输入单独转录，最终评审仍比较实际输出。任务关键内容无法可靠确定时，agent 调用 `workflow_stop`，以 `uncertain` 结束，不导出成功结果、不增加修正次数、不请求补充分析。初始分析或格式校验失败则不启动 dsh，报告标明 `initial_perception` 阶段。

## 安装与运行

支持 Linux x86_64（glibc ≥ 2.28）及多卡 NVIDIA。预先准备 Conda、Git 和兼容 PyTorch CUDA 运行库的 NVIDIA 驱动；不需要系统 Node 或 FFmpeg。

在 `v1/` 中执行：

```bash
./scripts/setup_env.sh
cp config/local.example.json config/local.json
```

编辑 `config/local.json`，填写权重路径和可见 GPU 编号。示例中的 `${MODEL_ROOT}`、`${AUK_WEIGHTS}` 可换成实际路径，或者设置对应环境变量。默认使用远端 Qwen3-Omni；先按 [Qwen 说明](docs/qwen.md) 独立建立 SSH 通道，再配置 DeepSeek：

```bash
export DEEPSEEK_API_KEY='你的密钥'
./run doctor
./run run --audio /path/input.wav \
  --instruction '将整段音频的音量降到原来的一半，其他保持不变' \
  --output-dir ./runs/volume-001
```

安装自动获取固定版本的官方 dsh、AuK、SAM 和 Qwen 插件，创建独立 Conda 环境。源码、工具和安装记录保存在 `.runtime`；权重由用户准备。默认环境位于当前 Conda 安装的 `envs` 下，可用 `./scripts/setup_env.sh --env-root /your/envs` 指定位置。之后 `./run` 使用已记录的环境，不依赖终端当前激活的 Python。无参数重复安装沿用上次成功安装的位置，不另建默认同名环境。

输出目录必须不存在或为空。完成后包含：

- `output.wav`：正常完成流程的当前选定输出，浮点 WAV，不自动归一化；初始分析失败或 workflow_stop 时不生成。
- `report.json`：评审状态、峰值、修正次数及输出路径。
- `project.json`、`assets/`：工程状态，以及原始和所有衍生资产。
- `renders/`：每次混合导出的候选。
- `events/`、`logs/`、`.dsh/sessions/`：工具操作、模型进程和完整 dsh 会话记录。
- `runtime-config.json`、`environment.json`：不含密钥的运行配置、代码及依赖版本。

退出码 `0` 表示最终评审通过；`2` 表示失败、未确认、评审错误或运行异常。存在输出文件不等于编辑成功。Qwen 是开发阶段的评审器，不等于比赛评分结果。

已有工程可以离线重新导出，不需要 API：

```bash
./run render --project ./runs/volume-001
```

## 配置与凭据

`config/default.json` 是通用默认值；`config/local.json` 自动加载且不纳入 Git。额外的 `--config /path/override.json` 在本机配置之后覆盖。相对路径以填写它的配置文件所在目录为基准，支持 `~` 和已设置的环境变量；未设置的路径变量会明确报错。

完整模型文件：

| 插件 | 必备资源 |
| --- | --- |
| editing / AuK | 同目录的 `config.yaml`、`auk_base.safetensors`、`vae.safetensors`；完整 Qwen2.5-Omni-3B 目录（包含 tokenizer 和全部权重分片） |
| editing / SAM | 完整 sam-audio-large、t5-base、sam-audio-judge、pe-a-frame-large 目录；T5、judge 和时间定位模型必须带 tokenizer；CLAP 的 `630k-best.pt`，以及完整 `roberta-base` 缓存 |
| perception / Qwen | 默认远端服务地址和模型名，无 HTTP 密钥；选择 cloud 时才需要云端密钥；调用机无需 Qwen 感知模型权重 |

权重来源和已验证版本见 [安装说明](docs/installation.md)。源码、Python 和工具路径由安装记录决定，用户配置不能覆盖源码或工具。需要复用已有模型环境时，**安装前**在本机配置的 `auk.python`、`sam.python` 中填写其 Python 路径；安装程序只验证，不修改这些环境。修改这两项后必须重新安装验证，运行不会直接切换解释器。

密钥优先使用环境变量；Qwen 云端配置单独放入 `qwen.cloud`，远端不读取它。也支持在对应分区填写 `api_key_file`，指向仅含单行密钥的私人文件。密钥内容不保存到配置副本或日志。服务地址及模型名按“显式配置 → 环境变量 → 默认值”选择。

DeepSeek 默认地址为 `https://api.deepseek.com`；Qwen 默认远端地址为 `http://127.0.0.1:18001/v1`，通过 `qwen.remote.base_url` 更改。云端地址单独配置在 `qwen.cloud.base_url`。DeepSeek 默认请求 `deepseek-chat`，服务商实际返回的模型名以会话/PE 记录为准。

GPU 编号由 `sam.device`、`sam.judge_device` 和 `auk.device` 显式指定（按 CUDA_VISIBLE_DEVICES 后的可见编号）；模型按需加载，任务结束后关闭。当前不提供多任务 GPU 调度，同一配置请串行运行任务。

SAM 默认开启自动时间定位（`sam.predict_spans=true`），逐个生成 8 个候选（`sam.reranking_candidates=8`），按 `5 × CLAP + JudgeOverall` 选取最高分候选，返回同一候选的 target 和 residual。全部候选计为一次分离调用，不消耗多次修正额度；评分只属于 target。候选音频、时间标记、种子和分数保留在本次工程中，便于复现。

`sam.span_checkpoint` 指向完整 pe-a-frame-large 目录，`sam.clap_checkpoint` 指向 CLAP 权重文件，`sam.hf_cache` 指向包含 `roberta-base` 的 Hugging Face `hub` 缓存目录。配置模板提供 `${MODEL_ROOT}` 路径示例；缓存需包含 tokenizer、config 和完整模型权重。`doctor` 使用 SAM 环境离线检查，不自动下载。显式关闭自动定位后不要求时间定位权重，CLAP 评分仍需要其权重和缓存；缺失依赖不会自动减少候选或关闭定位。

分离提示应描述要保留的声音，采用简短小写短语。提取全部语音优先用 `speech`；只在指定说话人时添加必要特征，不混入 `extract` 等命令或 `clean dry` 等效果要求。

Qwen 每次完整描述、转写或评审默认最多 600 秒（`qwen.total_timeout_seconds`），包含全部窗口和格式修复（cloud 还包括官方网络重试，remote 不自动重试网络请求）。超时会终止对应进程并记录错误，不触发音频重新生成。

## 三个插件的边界

| 插件 | 能力 |
| --- | --- |
| editing | `sam-separation-tool` 返回配套 target/residual；`AuK-tool` 支持整段内容、表达方式编辑、语音增强，以及 zero-shot / instruct TTS。两套模型独立运行，均只生成新资产 |
| planning | 创建、替换和移除 AudioClip；调整位置、偏移、gain、包络、独立速度和音高 |
| mixing | 按时间位置求和并导出；V1 不启用 Mixer gain 和效果器 |

三个 dsh 插件调用同一个 Python 服务，不各自保存工程。Qwen 的描述、转写和项目评审作为配套能力接入；其底层请求复用官方插件。

- AudioSample 是资产；音频文件不被后续操作覆盖，`domain` 暂时统一为 `speech`。
- AudioClip 是播放实例；不定义 arrangement track。`duration = (source.duration - source_offset) / playback_rate`，不可直接赋值。
- `gain` 是线性幅度倍率，`0.5` 是半幅、约 −6.02 dB。包络是 `[[片段内秒数, 相对倍率], ...]`，线性插值并与 gain 相乘，端点外保持端点值。
- 分离结果进入播放时，使用原子替换移除原始播放实例，原始资产仍在库中。
- 不切割短语，不让其他片段随编辑时长自动移动。变调不变速，变速不变调。
- 六路 Mixer 和 master 的基础增益结构默认旁路，不限制片段数量。
- 一次任务最多自动修正一次。明确失败后才允许修正，模型重试从编辑前资产开始。评审错误或不确定不会触发盲目重新生成。
- 支持 libsndfile 可读的单/双声道输入。有输入录音时，输出沿用其采样率和声道布局；纯文本/仅参考音频任务由首个生成资产确定输出格式；模型资产保留原生格式，播放时转换。浮点输出可保留超过满幅的峰值，报告会标记，不私自降低音量。
- 默认限制输入及导出为 600 秒、5,000 万个声道采样值，可通过 `render_limits` 调整；超限返回错误，不分配巨大的时间线数组。

## 固定版本与测试

源码版本在 `config/sources.lock.json`，Python 及系统库的完整 Conda 记录在 `environments/*.conda.lock`，Python 依赖在 `requirements.lock` 和 `environments/{auk,sam}.lock`。所有 Git 依赖固定完整 commit。重复安装检查实际版本，不自动升级；错误版本或被修改的源码会报错。

主环境 Python 3.11.16，AuK Python 3.10.21 / PyTorch 2.7.1，SAM Python 3.11.16 / PyTorch 2.8.0。Node 24.19.0 与 DSP FFmpeg 7.0.2 由项目提供，SAM 使用自己环境中的 FFmpeg 7.1.1 共享库。

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pytest -q
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pip check
```

上述命令自动读取实际环境位置。完整功能由 `./scripts/setup_env.sh` 安装，单独 `pip install .` 不安装模型环境或工具。

安装记录是运行路径的唯一依据；旧配置不自动转换，旧路径不作为备用入口。

更多说明：[安装与迁移](docs/installation.md)、[dsh 接入](docs/dsh.md)、[Qwen 配置](docs/qwen.md)、[模型适配](speech_agent/engines/README.md)。

## 已知边界

V1 的最小模型处理单位是整个 sample。AuK 可能改变非目标细节，SAM 分离结果之和也不保证逐点重构输入；评审会记录这些变化。SAM 已支持多候选选优，但不保证严格局部保持；AuK 暂无多候选搜索。音乐与音效生成、模型路由、EQ/效果器、多轮用户编辑均不在本版范围内。

评审检查文字和听感上的保持，不要求模型输出的非目标部分逐采样点相同。只有纯音量/原样输出任务，才使用线性 gain 拟合与波形残差判断精确倍率。

## 语音生成

```bash
./run run --instruction 'Generate speech saying "Welcome home." in a calm adult voice.' --output-dir runs/tts-new
./run run --reference-audio /path/voice.wav --instruction 'Generate new speech saying "Welcome home." using the reference speaker voice.' --output-dir runs/reference-tts-new
```

`--audio` 是待编辑录音，`--reference-audio` 仅导入声音参考，不进入播放。两种 TTS 均经同一个 `AuK-tool` 调用；不传音频 ID 是 instruct TTS，传 `reference_sample_id` 是 zero-shot TTS，传 `sample_id` 是编辑，后两者互斥。工具不再接受 `edit_kind`。

默认由官方 PE 估计时长，也可由工具参数 `target_duration` 指定正数秒。V1 每个任务生成一段完整语音，最多一次经明确失败评审授权的修正。TTS 评审检查新文本和声音要求，不要求保留参考原话；完整语音或参考超过评审容量时返回 uncertain。旧工具名和独立 separation 插件入口已移除，历史实验目录保留原始记录。

修正后仍失败，可以放入最后候选并导出，报告保持 fail。未经改变的候选已有 uncertain 或 judge_error 时，最终渲染继承此结论，不通过换评审入口重新取得 pass。

Qwen 后端由 `qwen.provider` 统一选择，默认为 `remote`，可显式切换为 `cloud`。远端默认每次实际上传不超过 60 秒，编辑评审的 A/B 拼接总长也计入限制；TTS 无法完整容纳则返回 uncertain。旧平铺 Qwen 连接配置需迁入对应后端。第一版按任务串行运行；详见 [Qwen 配置与独立通道](docs/qwen.md)。
