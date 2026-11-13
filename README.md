# Speech Editing Agent V1

使用 dsh 决策，SAM-Audio 分离，AuK + PE 生成和编辑语音，Stable Audio 3 + PE 生成和编辑音乐、音效，可配置的远端 Qwen3-Omni 或 Qwen-MM-Plugins 云端服务提供音频事实观察；可选 MuScriptor/MOSS 提供音乐证据。支持单次任务和终端多轮会话；不提供图形界面。

音频理解通过 [omni-lens 插件](docs/omni-lens.md) 按需调用。speech skill 对新输入建立声音概览，再根据请求分析词句、说话者、背景和保留要求。原始输入、中间资产和导出结果均可分析。

同一个 Agent 按默认 skill 制定计划、逐步执行并根据结果调整。计划使用官方 `todo_write`，在终端显示并随会话保存。可委派原生子 Agent 并行分析或生成候选，主 Agent 统一修改播放和交付。采用 SAM/AuK 结果前须验证目标和保留项，音频修改成功后导出并明确完成；纯分析可无导出完成。DSH 结合独立观察与数值证据说明结论，披露估计及冲突。音频工具/引擎调用预算仍由配置控制。AuK 保留官方 PE 与内部 Qwen 转录，和公开转录工具共用缓存。

## 安装与运行

支持 Linux x86_64（glibc ≥ 2.28）及多卡 NVIDIA。预先准备 Conda、Git 和兼容 PyTorch CUDA 运行库的 NVIDIA 驱动；不需要系统 Node 或 FFmpeg。

在项目根目录执行：

```bash
./scripts/setup_env.sh
cp config/local.example.json config/local.json
```

编辑 `config/local.json`，填写权重路径和可见 GPU 编号。示例中的 `${MODEL_ROOT}`、`${AUK_WEIGHTS}` 可换成实际路径，或者设置对应环境变量。默认使用远端 Qwen3-Omni；先按 [Qwen 说明](docs/qwen.md) 独立建立 SSH 通道，再配置 DeepSeek：

```bash
export DEEPSEEK_API_KEY='你的密钥'
./run models start
./run doctor
./run run --audio /path/input.wav \
  --instruction '将整段音频的音量降到原来的一半，其他保持不变' \
  --output-dir ./runs/volume-001
```

安装使用固定的官方 `@deepseek-ai/dsh@0.2.0-rc.2` 编译发布包，以及按需选择的 AuK、SAM、Stable Audio 3、ACE-Step 与固定 Qwen 插件，模型使用独立 Conda 环境。发布包、模型源码、工具和安装记录保存在 `.runtime`；权重由用户准备。默认环境位于当前 Conda 安装的 `envs` 下，可用 `./scripts/setup_env.sh --env-root /your/envs` 指定位置。之后 `./run` 使用已记录的环境，不依赖终端当前激活的 Python。无参数重复安装沿用上次成功安装的位置，不另建默认同名环境。

默认安装基础环境与 enabled 模型（默认 SAM/AuK/Stable Audio/ACE-Step），也可以只安装基础环境或显式增加模型：

```bash
./scripts/setup_env.sh --base-only
./scripts/setup_env.sh --models stable_audio ace_step
```

只安装基础环境时，将 `model_services.enabled` 设为 `[]`。禁用且未安装的模型不影响播放、渲染与感知；启用缺失模型会给出安装提示。已有环境只验证，不修改。详见 [安装说明](docs/installation.md)。

上述 `run` 命令的输出目录必须不存在或为空。完成后包含：

- `output.wav`：明确完成的当前导出，浮点 WAV，不自动归一化；纯分析或 workflow_stop 可无此文件。
- `report.json`：完成状态、峰值、输出路径及当前导出的最近评审（`review`）。
- `project.json`、`assets/`：工程状态，以及原始和所有衍生资产。
- `operations.jsonl`：每次成功模型或 DSP 操作的输入、输出关系与必要参数，不自动进入 LLM 上下文。
- `renders/`：每次混合导出的候选。
- `midi/`：完整 MuScriptor 转录的不可变 JSON 与 SMF；绑定原音频及范围，可能不存在。
- `turns/<id>/`：独立轮次的预算、观察、评审、状态和执行记录；DSH 原生会话由会话协调层保存，模型服务日志位于安装目录的 `model-services/` 中。
- `runtime-config.json`、`environment.json`：不含密钥的运行配置、代码及依赖版本。

退出码 `0` 表示 Agent 已显式完成当前任务（`completed`）；`2` 表示未完成、主动停止或运行异常。未调用 `workflow_finish` 时为 `incomplete`，程序不会补做导出。完成状态不代表声音质量已验证；模型观察也不等于比赛评分结果。

已有工程可以离线重新导出，不需要 API：

```bash
./run render --project ./runs/volume-001
```

## 多轮会话

```bash
./run chat                     # ./run 不带参数也进入交互模式
```

启动后显示当前工作目录的会话列表，使用以下命令：

```text
/new --audio /path/input.wav
将音量降到原来的一半，其他保持不变
在当前结果上把音量提高 20%，其他保持不变
/sessions
/fork
/resume session-完整ID
/delete session-完整ID
/exit
```

每个会话保留一个音频工程和完整对话。每条普通消息独立执行，使用新的计划和音频调用预算；明确完成后更新当前播放状态。未完成、主动停止、错误或中断时恢复本轮开始状态，候选音频和记录仍保留。`Ctrl+C` 在执行中取消本轮，空闲时退出。

`/fork` 复制最近已结束的一轮，分支之间的音频与工程独立。`/delete` 先显示目标目录，输入 `yes` 后永久删除该会话全部文件；不会删除外部输入、其他分支或模型。会话正在被其他进程使用时不能删除。

默认保存于启动目录的 `.speech-agent/sessions/`；可通过 `./run chat --sessions-dir /path/sessions` 或配置项 `sessions_dir` 更改。旧 `runs/`、`_exp/` 工程不自动迁移。详见 [会话说明](docs/sessions.md)。

## 配置与凭据

模型默认值和配置类型由 `speech_agent/models/registry.py` 定义，`config/default.json` 保存其余默认设置；`config/local.json` 自动加载且不纳入 Git。额外的 `--config /path/override.json` 在本机配置之后覆盖。先合并最终值，再解析路径；相对路径以填写该值的文件所在目录为基准，支持 `~` 和环境变量。只检查当前命令需要的模型路径，未使用的模型占位符不阻止运行；未知配置字段会报错。

`plugins.<插件名>.enabled` 控制插件，`tools` 选择该插件中的工具；工具还必须被 `model_services.enabled` 允许。插件说明与工具描述位于 `resources/prompts/plugins/<插件名>/`，Agent 身份说明位于 `resources/prompts/persona.md`。speech、环境声/音效、music 及混合任务统一使用 [sound editing superpowers](docs/sound-editing-superpowers.md) 的十二个协作技能，位于 `skills/sound_editing_superpowers/`。配置格式、描述修改示例及官方 skills 加载方式见 [dsh 配置说明](docs/dsh.md)。

[omni-lens](docs/omni-lens.md) 支持局部观察、离线数值测量，以及配置本地模型后的 BeatThis 节拍估计。工具的输入、配置和能力限制见对应使用说明。

默认配置及 `all-audio` 开放 SAM-Audio、AuK、Stable Audio 和 ACE-Step。仅需语音工具时可选择 `speech`，不要求 Stable Audio/ACE-Step 在线：

```bash
./run --config config/profiles/speech.json chat
./run --config config/profiles/speech.json models start
```

这些配置使用同一技能目录，通过工具和模型开关限制实际能力。本机路径、设备和凭据保留在 `local.json`。均启用 omni-lens、Playing 和前台子 Agent；默认并行两个子任务，主 Agent 收齐结果后继续。终端 `/fork` 复制独立会话，与任务委派 `subagent_fork` 不同。

完整模型文件：

| 插件 | 必备资源 |
| --- | --- |
| editing / AuK | 同目录的 `config.yaml`、`auk_base.safetensors`、`vae.safetensors`；完整 Qwen2.5-Omni-3B 目录（包含 tokenizer 和全部权重分片） |
| separation / SAM | 完整 sam-audio-large、t5-base、sam-audio-judge、pe-a-frame-large 目录；T5、judge 和时间定位模型必须带 tokenizer；CLAP 的 `630k-best.pt`，以及完整 `roberta-base` 缓存 |
| omni-lens / Qwen | 默认远端服务地址和模型名，无 HTTP 密钥；选择 cloud 时才需要云端密钥；调用机无需 Qwen 感知模型权重 |

权重来源和已验证版本见 [安装说明](docs/installation.md)。源码、Python 和工具路径由安装记录决定，用户配置不能覆盖源码或工具。需要复用已有模型环境时，**安装前**在本机配置的 `auk.python`、`sam.python`、`stable_audio.python`、`ace_step.python` 中填写其 Python 路径；安装程序只验证，不修改这些环境。修改这些项后必须重新安装验证，运行不会直接切换解释器。

密钥优先使用环境变量；Qwen 云端配置单独放入 `qwen.cloud`，远端不读取它。也支持在对应分区填写 `api_key_file`，指向仅含单行密钥的私人文件。密钥内容不保存到配置副本或日志。服务地址及模型名按“显式配置 → 环境变量 → 默认值”选择。

主 Agent 使用独立的 `dsh` 配置：默认 `deepseek-flash`、Messages 地址 `https://api.deepseek.com/anthropic`、回复上限 8192 tokens。现有 `deepseek` 配置继续供 PE 使用，默认 `deepseek-chat` 和 `https://api.deepseek.com`；两者可以共用 `DEEPSEEK_API_KEY`，模型和接口分别配置。Qwen 默认远端地址为 `http://127.0.0.1:18001/v1`，通过 `qwen.remote.base_url` 更改。云端地址单独配置在 `qwen.cloud.base_url`。

GPU 编号由 `sam.device`、`sam.judge_device` 和 `auk.device` 显式指定（按 CUDA_VISIBLE_DEVICES 后的可见编号）。模型服务启动时加载；run/chat 退出仅回收本次新启动的服务，预先启动的服务保留。SAM 仍采用原有 CPU/GPU 分阶段搬运。用 `./run models status` 查看状态，`./run models stop` 停止并释放模型。三个命令均支持 `--engine sam|auk|stable_audio|ace_step|muscriptor|moss_music|all`；省略时使用 `model_services.enabled`。run/chat 启动时等待 enabled 中的全部模型就绪，即使对应工具隐藏；每轮只检查实际开放工具涉及的服务，允许取消后重新加载模型。模型管理命令不受插件工具筛选影响。同一模型依次处理请求，当前不提供多任务 GPU 调度。

默认 SAM 服务地址为 `http://127.0.0.1:18002`，AuK 为 `http://127.0.0.1:18003`，分别通过 `sam.service_url`、`auk.service_url` 修改，仅支持本机。运行记录默认保存在安装目录下的 `model-services/`，可用 `model_services.state_dir` 指定双方共享的目录；凭据文件仅当前用户可读。修改模型、设备、PE 配置或服务凭据后，需要停止并重新启动服务。run/chat 在入口加载 enabled 中的全部模型，复用配置匹配的原有服务；退出只停止本次新启动的服务。doctor、render 和 models status 不自动启动。

取消正在推理的任务或推理超时会结束对应模型进程，服务保留，下次请求重新加载。chat 的正常轮次完成、取消尚未执行的请求不会关闭已加载模型；run/chat 退出会回收本次新启动的服务，保留预先启动的服务。详细使用与验收见 [常驻模型服务](docs/model-services.md)。

SAM 默认开启自动时间定位（`sam.predict_spans=true`），逐个生成 8 个候选（`sam.reranking_candidates=8`），按 `5 × CLAP + JudgeOverall` 选取最高分候选，返回同一候选的 target 和 residual。全部候选计为一次分离调用，只占一次引擎调用预算；评分只属于 target。候选音频、时间标记、种子和分数保留在本次工程中，便于复现。

`sam.span_checkpoint` 指向完整 pe-a-frame-large 目录，`sam.clap_checkpoint` 指向 CLAP 权重文件，`sam.hf_cache` 指向包含 `roberta-base` 的 Hugging Face `hub` 缓存目录。配置模板提供 `${MODEL_ROOT}` 路径示例；缓存需包含 tokenizer、config 和完整模型权重。`doctor` 使用 SAM 环境离线检查，不自动下载。显式关闭自动定位后不要求时间定位权重，CLAP 评分仍需要其权重和缓存；缺失依赖不会自动减少候选或关闭定位。

分离提示应描述要保留的声音，采用简短小写短语。提取全部语音优先用 `speech`；只在指定说话人时添加必要特征，不混入 `extract` 等命令或 `clean dry` 等效果要求。

Qwen 每次完整描述或转写默认最多 600 秒（`qwen.total_timeout_seconds`），包含全部窗口（cloud 还包括官方网络重试，remote 不自动重试网络请求）。超时会终止对应进程并记录错误，不触发音频重新生成。

## 插件边界

| 插件 | 能力 |
| --- | --- |
| separation | `ACEStep-separate-tool` 提取音乐声部；`sam-separation-tool` 返回配套 target/residual，只生成新资产 |
| editing | `ACEStep-edit-tool` 编辑音乐；`AuK-edit-tool` 编辑语音；`StableAudio-edit-tool` 变换、局部重生成或续写音乐与音效，只生成新资产 |
| generation | `ACEStep-generate-tool` 生成音乐与歌曲；`AuK-generate-tool` 生成语音；`StableAudio-generate-tool` 生成音乐与音效，只生成新资产 |
| dsp | `dsp_apply` 按素材起终点、增益、速度和音高生成新 AudioSample，不改变播放 |
| playing | 管理 Playlist 中的 AudioClip；调整播放范围及属性；通过 `mixing_render` 求和导出 |
| workflow | `workflow_finish` 明确完成，`workflow_stop` 明确停止 |
| omni-lens | 按需听音、转录、独立 A/B 观察与可选音乐分析 |

音频 dsh 插件调用同一个 Python 服务，不各自保存工程。omni-lens 通过配置选择远端服务或官方 Qwen 云端插件。

- AudioSample 只保存音频数据、采样率、文件路径和 ID；声道数与时长由音频计算。不保存类别或操作历史，内容判断由 omni-lens 提供。新工程格式为 v6；只接受 v6，旧格式拒绝打开且不迁移。
- AudioClip 是播放实例；不定义 arrangement track。`duration = (有效终点 - source_offset) / playback_rate`，不可直接赋值。`source_end` 是原素材内的秒数，默认 `None` 表示素材末尾；必须晚于起点且不超过素材时长。
- `gain` 是线性幅度倍率，`0.5` 是半幅、约 −6.02 dB。不支持包络或自动化；`position` 保存在 AudioClip 中，Playlist 管理 Clip。多个 Clip 可引用同一资产，独立调整播放属性。
- 分离结果进入播放时，若原素材已有对应 Clip，使用原子替换移除该播放实例；没有对应 Clip 时，使用 `playing_add` 显式加入选定结果。原始资产仍在库中。
- 支持按明确素材时间裁切；转录本身不提供可靠的逐词时间。其他片段不会随编辑时长自动移动。变调不变速，变速不变调。
- 每个工程一个 Playlist，保存片段引用及输出格式。片段可以重叠，重叠部分相加、间隔为静音；没有轨道数限制、Mixer 或 master gain。
- LLM 可依据证据重复编辑和观察，无需修正标志。默认每任务最多 60 次音频工具调用、6 次引擎调用；官方 skill、todo 工具不计入音频预算，整个任务仍受总时限约束。最小修改和重试策略由 skill 指导。
- 支持 libsndfile 可读的单/双声道输入。所有新建工程均由首次显式放入 Playlist 的资产确定输出采样率和声道布局；模型资产保留原生格式，播放时转换。浮点输出可保留超过满幅的峰值，报告会标记，不私自降低音量。
- 默认限制输入及导出为 600 秒、6,000 万个声道采样值，可通过 `render_limits` 调整；超限返回错误，不分配巨大的时间线数组。

## 工程格式

`AudioSample` 是静态资产；`AudioClip` 引用素材并保存播放属性；`Playlist` 持有全部片段及输出格式。素材保持原样，Playing 在播放时执行 DSP；`dsp_apply` 则将指定处理保存为另一个独立素材。`project.json` 使用 `version: 6`，播放状态统一保存在 `playlist` 中，片段位于 `playlist.clips`。导出记录保存完整 Playlist 快照，播放属性或输出格式变化后，旧导出不能用于完成当前任务，旧观察不能证明变化后的声音。

新建工程的 Playlist 为空，导入输入或参考音频不预留静音时长，也不初始化输出格式；由 Agent 使用 `playing_add` 显式加入需要输出的片段。非空 Playlist 从时间零导出到最后一个片段结束。移除全部片段后，只有已有正值 `playlist.empty_duration` 时才能导出该时长的静音；该备用时长不影响非空 Playlist 的长度。没有片段且没有备用时长的 Playlist 不能导出。

`operations.jsonl` 每行对应一次成功的模型或 DSP 素材处理，SAM target/residual 共用一条；普通导入和 Playing 渲染不新增此记录。DSP 记录输入素材、实际参数、输出素材和所属轮次。来源关系用于追溯生成输入；参考由 DSH 根据任务明确选择。已有 SAM 详细追踪文件只保存相对路径引用；不重复保存候选列表、音频属性或工程快照。操作记录在失败轮次后保留，随会话分支复制。

`playing_inspect` 不返回操作历史。模型工具只返回资产 ID、时长、操作类型和安排播放必需的信息；完整生成参数不进入工具结果。dsh 仍保存它实际收到的对话与工具消息。

只接受 v6 工程，v5 及更早格式均拒绝打开，不提供迁移。需要复用旧输出时，将旧 `output.wav` 作为新任务的输入。

## 固定版本与测试

源码版本在 `dependencies/sources.lock.json`，Python 及系统库的完整 Conda 记录在 `dependencies/environments/*.conda.lock`，Python 依赖在 `dependencies/requirements.lock` 和 `dependencies/environments/{auk,sam,stable_audio,ace_step}.lock`。DSH 固定官方 npm 版本并记录对应 commit，所有 Git 依赖固定完整 commit。重复安装检查实际版本和可执行入口，不自动升级；错误版本或被修改的模型源码会报错。

主环境 Python 3.11.16，AuK Python 3.10.21 / PyTorch 2.7.1，SAM Python 3.11.16 / PyTorch 2.8.0。Node 24.19.0 与 DSP FFmpeg 7.0.2 由项目提供，SAM 使用自己环境中的 FFmpeg 7.1.1 共享库。

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pytest -q
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pip check
```

上述命令自动读取实际环境位置。完整功能由 `./scripts/setup_env.sh` 安装，单独 `pip install .` 不安装模型环境或工具。

安装记录是运行路径的唯一依据；旧配置不自动转换，旧路径不作为备用入口。

更多说明：[安装与迁移](docs/installation.md)、[dsh 接入](docs/dsh.md)、[Qwen 配置](docs/qwen.md)、[模型适配](speech_agent/models/README.md)。

`docs/` 只维护当前版本的安装、配置、使用、架构和测试方法说明。临时实施计划、实验报告、验收记录及其产物放在 `.runtime/`，不纳入 Git；其中仍适用的操作方法和能力限制应整理进相应的正式指南。

## Python API 与模型验证

不经过 Agent 即可直接使用音频工程：

```python
from speech_agent.audio import Project

project = Project.create('runs/python-new', 'input.wav')
clip = project.add_clip(project.original_sample_id)
project.update_clip(clip.clip_id, gain=0.5)
print(project.export()['path'])
```

`ToolExecutor` 接受明确的 `TurnContext`；`EngineManager` 可直接连接模型服务，均不启动 DSH。[代码结构与扩展](docs/architecture.md) 说明八个包的职责、模型/工具注册以及完整 Python 示例。

实际注册模型推理使用统一维护入口，输出目录需为新目录或空目录：

```bash
./run models validate --engine all --audio /path/speech.wav --device cuda:5 \
  --output-dir .runtime/validation/all-models-new
```

先确认示例中的 GPU 空闲。省略 `--engine` 只验证 enabled；`all` 选择注册表全部模型。命令顺序启动私有服务，验证真实推理与借用/退出规则，保留音频和诊断，退出只清理自有实例。AuK 调用真实 Qwen 转录，AuK/Stable/ACE 调用真实 PE。详见 [模型与会话验证](docs/model-validation.md)。

## 音乐分析与数值证据

MuScriptor 估计音符并登记不可变 MIDI；MOSS 提供音乐事实描述。两者每个输入最多 30 秒，A/B 各自检查，长音频必须明确选择范围。主分支默认未启用；可在自定义配置中选择对应模型和工具，并按[安装说明](docs/installation.md)配置本地权重。实验分支默认使用完整能力配置，见[分支同步约定](docs/branch-sync.md)。

`dsp_midi_summary/query/compare` 检查估计音符，`dsp_transients` 给出能量及频谱瞬态候选，`dsp_envelope` 测量包络。音符数、瞬态候选数和语言模型事件数不能当作精确声学计数。应说明来源、范围、部分结果和不同方法的冲突；问题不得包含预期数量或已知修改。MIDI 不支持导入、编辑或重合成；音频改变后重新分析。详见 [omni-lens](docs/omni-lens.md) 和 [音乐分析说明](docs/music-analysis.md)。

## 已知边界

V1 的最小模型处理单位是整个 sample。AuK 可能改变非目标细节，SAM 分离结果之和也不保证逐点重构输入；DSH 需结合证据说明这些变化。SAM 已支持多候选选优，但不保证严格局部保持；AuK 暂无多候选搜索。Stable Audio 3 已支持音乐与音效生成、整段变换、局部重生成和续写；模型自动路由、EQ/效果器不在本版范围内。

DSH 用实际文字、独立听音与数值证据检查保留要求，不要求模型输出的非目标部分逐采样点相同。只有纯音量/原样输出任务，才使用线性 gain 拟合与波形残差判断精确倍率。

## 语音生成

```bash
./run run --instruction 'Generate speech saying "Welcome home." in a calm adult voice.' --output-dir runs/tts-new
./run run --reference-audio /path/voice.wav --instruction 'Generate new speech saying "Welcome home." using the reference speaker voice.' --output-dir runs/reference-tts-new
```

`--audio` 是待编辑录音，`--reference-audio` 仅导入声音参考，不进入播放。两种 TTS 均由 generation 的 `AuK-generate-tool` 提供：`instruction` 包含完整文本和声音要求；不传 `reference_sample_id` 是 Instruct TTS，传入则是 Zero-shot TTS。编辑由 editing 的 `AuK-edit-tool` 提供，必须传入 `sample_id` 和 `instruction`。两个工具都接受可选的 `target_duration`（秒）和 `seed`，共用现有 AuK 配置与常驻服务，不重复加载模型。旧的合并工具名已移除。

默认由官方 PE 估计时长，也可由工具参数 `target_duration` 指定正数秒。每次工具调用生成一段语音，LLM 可调整请求再次生成或继续编辑；仍受总调用预算约束。TTS 检查实际新文本和声音要求，不要求保留参考原话；观察范围不足时由 DSH 说明未验证的内容。旧的合并工具名不再注册；separation 仍为独立插件。历史实验目录保留原始记录。

主分支保留 `omni_review` 及 pass/fail/uncertain/judge_error 评审结果，完成报告保存当前导出的最近评审。评审不构成自动保存门槛。实验分支的独立观察与证据引用流程暂缓合入，见[分支同步约定](docs/branch-sync.md)。

Qwen 后端由 `qwen.provider` 统一选择，默认为 `remote`，可显式切换为 `cloud`。远端问答与转录按配置分窗；主分支的单段及成对评审按原有覆盖和容量规则处理，范围不足时明确披露。旧平铺 Qwen 连接配置需迁入对应后端。第一版按任务串行运行；详见 [Qwen 配置与独立通道](docs/qwen.md)。

## Stable Audio 3

采用 Medium post-trained，输出 44.1 kHz 双声道，最长 380 秒。两个 tools 共用一个常驻服务和一个官方推理实例。

配置 `stable_audio.config`、`checkpoint`、`t5_path`、`device`；目录模板见 `config/local.example.json`。模型版本、源码和依赖均固定，独立 Conda 环境由安装脚本创建。默认服务端口 18004，修改 `stable_audio.service_url` 可调整。

```bash
./run models start --engine stable_audio
./run run --instruction '生成一段 6 秒的独奏钢琴旋律，不加入其他乐器。' --output-dir runs/piano-new
./run models status --engine stable_audio
```

`StableAudio-generate-tool` 要求 instruction 和 target_duration；`StableAudio-edit-tool` 要求 sample_id、instruction 和 mode。整段变换使用 audio_to_audio + strength（0–1，1 会失去原音频影响）；局部重生成使用 inpaint + regions；续写使用 continuation + 最终总时长 target_duration。除续写外保持源时长。所有结果是完整的新 AudioSample，只有 Playing 可以将其加入或替换到 Playlist。

两个 tools 自动执行 DeepSeek PE，规则在 `resources/prompts/stable_audio_pe.json`：保守转换目标声音描述，不添加未要求的声音，不改变操作参数。agent 可先用 omni-lens 听音，再通过 source_description 提供编辑上下文；工具不强制调用 Qwen。必要的 instruction、最终 prompt 和实际生成参数保存在 `operations.jsonl`；模型配置与版本沿用本次工程的运行配置记录。生成工具不再填写资产类别。

通过 model_services.enabled 选择模型；未启用的模型不阻止任务，也不向 LLM 提供其工具。run/chat 启动时准备已启用模型，工具调用要求对应服务可用。推理保留官方完整流程；inpainting 不承诺区间外波形完全相同。模型不支持精确 TTS 或歌词生成。音乐/音效通过独立观察与数值证据检查；范围不足、部分生成和模型冲突均需披露。

## ACE-Step 1.5

2B Base 与 1.7B 音乐 LM 共用常驻服务，三个 tools 分别属于 Generation、Editing、Separation。支持生成、改编、局部重做、前后延展、声部提取与编配，也支持 Flow-edit。使用专属 DeepSeek PE，输出为新的 48kHz 双声道资产，操作不会自动改变 Playlist。

只使用 ACE 时配置 `model_services.enabled: ["ace_step"]`，然后运行：

```bash
./run models start
./run run --instruction "生成 15 秒钢琴独奏，不要人声。" --output-dir runs/piano
./run chat
./run models status
./run models stop
```

安装和参数说明见 [ACE-Step](docs/ace-step.md)；时长上限 600 秒；局部观察不能证明整首满足要求。
