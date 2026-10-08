# 安装、配置与迁移

## 长期基础分支

`all_modality` 是长期维护的基础分支，日常代码修改和后续开发从该分支开始。服务器上的 `.worktrees/all_modality` 工作树长期保留，其 `.runtime` 自行保存固定版本的模型源码、DSH 依赖和 FFmpeg，不依赖临时工作树。GitHub 默认分支只决定新克隆和新建 PR 的默认目标，不会切换已有本地工作树。

`music-perception` 依赖长期保留的 `all_modality`：只读复用其中四个编辑/分离模型的固定源码、DSH node_modules、FFmpeg 和共享权重；MuScriptor/MOSS 是本分支新增的独立依赖。其他工作树也可以只读复用这里版本固定的模型源码、npm 依赖及共享权重，但必须保留各自的 `installation.json`、项目插件编译目录、服务状态和会话输出。不要链接整个 `.runtime` 或整个 DSH 包目录；不同分支的插件和服务状态不可互相覆盖。需要升级共享依赖时建立新版本目录，保留仍被引用的旧版本。

本机配置、凭据、权重、备份和运行结果继续留在 Git 之外。当前服务器的工作树共同依赖主工作树中的 `v1/.git`；保留 `all_modality` 时也必须保留这份 Git 数据。删除任何工作树或运行目录前，应检查是否仍被其他工作树引用。

## 安装内容

`setup_env.sh` 接受 `--config`、`--env-root`、`--runtime`。运行目录按显式 `--runtime`、`dsh.runtime_dir`、已记录目录、默认 `.runtime` 选择；参数与显式配置冲突时立即报错。环境根目录按 `--env-root`、当前项目已记录位置、首次 Conda 默认目录选择。主环境、模型环境和 Node 工具环境各自独立；Conda/PyPI 包使用清华镜像。模型源码从官方 HTTPS 仓库获取完整固定 commit；DSH 使用官方 npm 发布的 `@deepseek-ai/dsh@0.2.0-rc.2` 及同版本运行包，安装在独立的 `packages/dsh-0.2.0-rc.2` 目录。启动使用发布包中的编译文件，不修改官方源码。成功的 `installation.json` 是主环境、模型环境、源码及工具位置的共同依据；启动前检查模型源码、DSH 发布包及工具版本。Python 环境路径由安装记录保存；模型源码始终从项目指定目录加载。

默认安装基础运行环境与 `model_services.enabled` 中的模型（默认 SAM、AuK、Stable Audio、ACE-Step）。`--base-only` 仅安装基础环境；`--models sam auk` 显式选择模型，可使用 registry 中的任意名称。重复执行基础或部分模型安装会保留其他已安装模型的记录。未安装且未启用的模型不影响基础功能；选择未安装模型时明确报错并给出安装命令，不自动安装。

普通首次安装不要求权重或 API 密钥已经到位。安装完成后填写本机配置，再执行 `./run doctor`。缺权重与安装失败是不同状态；doctor 返回非零并列出具体缺项，不代表安装程序需要下载权重。

`auk.python` / `sam.python` / `stable_audio.python` / `ace_step.python` / `muscriptor.python` / `moss_music.python` 是复用现有 Conda 环境的可选设置：检查 Python、所有必需包和 VCS commit，额外安装的包可以保留；不一致时报告差异，不执行 pip 修改。新用户不填这些项，由安装程序创建环境。当前服务器的原有模型 Python 和私人权重位置已迁入忽略提交的本机配置。

源码目录被修改时拒绝复用。安装失败不会发布成功记录；创建前保存在环境目录外的记录用于确认管理归属，可以再次执行同一命令完成本安装器创建的残缺环境。没有此记录的未知目录会被保留并报错。项目迁移后不要复制 Conda 环境，重新执行安装以生成当前路径；已有环境可按上述方式显式复用。

配置只保存运行参数，提示文本位于 `resources/prompts/`，源码与环境锁定位于 `dependencies/`。版本不可通过配置覆盖；输出源码版本来自锁定并检查过的源码，权重版本只有在实际文件的本地下载记录匹配锁定版本时才填写，缺少记录时为未知。

## 权重

本版本不自动下载权重。按模型发布方要求取得文件后，填写本机路径：

| 模型 | 来源 / 已验证版本 | 本地文件 |
| --- | --- | --- |
| AuK base | https://huggingface.co/tencent/AuK | config.yaml、auk_base.safetensors、vae.safetensors 同目录 |
| AuK 文本/音频编码器 | https://huggingface.co/Qwen/Qwen2.5-Omni-3B | 完整 snapshot，含 tokenizer、配置及全部分片 |
| Stable Audio 3 Medium | https://huggingface.co/stabilityai/stable-audio-3-medium/tree/27b5a21b791b1b033d193a9e1e3ce78493f102f9 | model_config.json、model.safetensors 及完整 t5gemma-b-b-ul2 目录；填写 stable_audio 配置中的相应路径 |
| SAM large | https://huggingface.co/facebook/sam-audio-large/tree/5f2cd3a9471a08c7282c06036be6893e18de8b70 | config.json、checkpoint.pt |
| SAM judge | https://huggingface.co/facebook/sam-audio-judge/tree/cd52eb977697cc0b25d4ecd309a88d4af46223ee | config.json、checkpoint.pt、tokenizer 文件 |
| T5 base | https://huggingface.co/google-t5/t5-base/tree/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 | config.json、模型权重、tokenizer.json 或 spiece.model |

当前 AuK 和 Qwen2.5 本机下载未保留可核实的 snapshot revision，因此不编造权重 commit；上述两个目录由用户提供，运行记录保存其配置路径。软件源码与依赖锁不等于任意权重或云 API 的结果保证。

V1 默认开启自动时间定位，逐个生成 8 个候选，按 `5 × CLAP + JudgeOverall` 选优。除 SAM、T5 和 judge 外，还需 pe-a-frame-large、CLAP 权重及包含 roberta-base 的 Hugging Face 缓存；配置字段见 [README](../README.md#配置与凭据)。模型默认离线加载。云端 Qwen API 和 AuK 的本地 Qwen2.5 编码器是两套独立资源。

## 环境细节

- Conda 主环境固定 Python 3.11.16，AuK 3.10.21，SAM 和 Stable Audio 3.11.16。
- SAM 的 `torchcodec` 需要 FFmpeg 7.1.1 共享库；独立 DSP FFmpeg 可执行文件不能替代这些库。
- `decord 0.6.0` 的发布 wheel 内部标签有误；安装脚本仅在新建/托管 SAM 环境中修正其安装元数据，代码和二进制不变。复用环境不被修改。
- DSP 使用固定 FFmpeg 7.0.2 Linux 构建，包含 Rubber Band；安装时执行实际滤镜测试。Node 固定 24.19.0；DSH 使用该环境的 npm 安装，验证版本、CLI 和原生扩展后才保存安装记录。重复安装复用已验证目录；损坏目录被保留并报错，需另选运行目录。
- GPU 配置是当前进程可见的编号；doctor 检查编号是否存在，但无法保证其他作业不会随后占用显存。
- `.runtime`、`config/local.json`、权重、输出、日志不纳入 Git；共享模板不包含个人路径或密钥。

## Stable Audio 3 安装

安装器会创建独立的 `speech-editing-agent-stable_audio` 环境，并将官方源码固定到 `779434a908193105335fd8d833418603625b2859`。`dependencies/environments/stable_audio.lock` 保留官方 `uv.lock` 的基础推理依赖闭包（Linux x86_64、Python 3.11），不安装 UI 或训练依赖。PyTorch/torchaudio 2.7.1+cu126 使用官方 CUDA 12.6 wheel；其他通用包使用清华源。Medium 必需的 Flash Attention 2.6.3 使用官方 README 推荐仓库中的固定 Python 3.11/CUDA 12.6/PyTorch 2.7 wheel；不降级到 SDPA。无需本机编译 CUDA。

权重由用户提供，不在安装或服务启动时自动下载。模型源码位于所选运行目录的 `sources/stable_audio-<commit>`，环境及源码位置写入同一份 `installation.json`。已有环境不被修复或覆盖；版本不符时选择新环境目录，或提供符合锁版本的环境。

`./run models start --engine stable_audio` 启动唯一常驻实例；`status` 检查状态，`stop` 显式停止。run/chat 自动准备 enabled 中的服务；正常退出回收本次启动的服务，保留预先启动的服务。

## 验证

先配置 model_services.enabled。run/chat 会自动准备选中的模型；需要跨多次运行保留服务时，使用 `./run models start` 预先启动。`./run doctor` 不调用付费 API、不加载大模型权重；检查模型服务连接、配置一致性、完整资产文件、实际源码版本、依赖和 import、GPU 编号及 FFmpeg 滤镜。模型服务启动不依赖 Qwen 连接；AuK 服务需要 DeepSeek 凭据供 PE 使用。

真实推理使用统一入口，省略 `--engine` 选择 enabled，`--engine all` 选择全部注册模型：

```bash
./run models validate --engine all --audio /path/test.wav --device cuda:5 \
  --output-dir .runtime/validation/models-new
```

示例设备须按当前 GPU 空闲情况调整。无需预先启动服务；命令顺序建立私有实例，执行真实推理和生命周期检查，退出仅停止本次自有实例。AuK 使用真实 Qwen 转录，AuK/Stable/ACE 使用真实 DeepSeek PE。输出和日志保留，旧诊断目录不会覆盖。详见 [验证说明](model-validation.md)。

从空运行目录安装、复用已有环境和权重，以及重复执行安装脚本的实测结果，见 [空运行目录部署验收](runtime-deployment-validation.md)。

## 旧设置清理

独立 dsh 命令、`--credentials-dir`、`environment.yml` 已删除。密钥统一使用环境变量或 `api_key_file`，环境变量优先，支持自定义 `api_key_env`。

以下设置会明确报错，请从用户配置中删除：`auk.repo`、`sam.repo`、`dsh.source_dir`、`dsh.node_path`、`dsp.ffmpeg_path`、`deepseek.api_key`、`qwen.api_key`。主 agent 使用 `dsh.model`（默认 `deepseek-flash`），PE 使用 `deepseek.model`；两者独立。源码和工具由安装器提供。也需要取消旧环境变量 `SPEECH_AGENT_ENV_ROOT`、`SPEECH_AGENT_NODE`，改用安装参数选择位置。

安装记录不存在时可建立新安装；损坏、不兼容或包含无效源码路径的现有记录不会自动修复或迁移。此时使用新的 `--runtime` 目录，并显式配置要复用的合格环境。没有自动寻找同名环境或系统工具的替代行为。

Qwen 默认选择远端服务，调用机不部署感知模型。原有平铺 Qwen 连接/凭据字段需移入 `qwen.cloud` 或 `qwen.remote`，通过 `qwen.provider` 显式选择。配置与独立 SSH 通道见 [Qwen 说明](qwen.md)。远端模式不要求 DASHSCOPE_API_KEY；DeepSeek 凭据仍必需。

## ACE-Step 安装

使用固定版本的 2B Base 和公共组件，下载目录必须保留 Hugging Face 下载 metadata，用于核对版本。版本在 `dependencies/sources.lock.json`，Base 为 `ACE-Step/acestep-v15-base`（e432212fec32b8965a14ffa57ae653438d6abd14），公共包为 `ACE-Step/Ace-Step1.5`（19671f406d603126926c1b7e2adc169acbcade22），仅需 vae、Qwen3-Embedding-0.6B、acestep-5Hz-lm-1.7B 三个目录。

首次完整安装传入两个目录；已有项目可以仅追加 ACE：

```bash
./scripts/setup_env.sh --models ace_step --ace-base-dir /path/to/base-snapshot --ace-common-dir /path/to/common-snapshot
```

安装程序创建私有 checkpoint 布局，复制小型配置/模型代码并链接大型权重，不覆盖共享下载目录。安装记录包含该路径，源码和依赖按锁文件校验。已有合格的 `ace_step.python` 只校验、不修改；新环境独立于 SA3，因为两者的 Torch/Transformers 版本不同。

配置 `ace_step.device` 和 `model_services.enabled` 后，使用 `./run models start --engine ace_step`。服务缺少权重时明确报错，不在启动或推理中自动下载。


## DSH 主 agent 配置

`dsh.base_url` 默认 `https://api.deepseek.com/anthropic`，`dsh.max_tokens` 默认 8192。`dsh.api_key_env` 默认 `DEEPSEEK_API_KEY`，可通过 `dsh.api_key_file` 指定密钥文件；允许与 PE 共享密钥，但模型和接口地址各自配置。

设置优先级为默认配置、环境变量、`config/local.json`、显式配置文件。主 agent 的环境变量为 `DSH_MODEL`、`DSH_BASE_URL`、`DSH_API_KEY_ENV`、`DSH_MAX_TOKENS`；`DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL` 仅控制 PE。密钥内容不写入运行配置或日志。

DSH 自动压缩长对话，`dsh.compaction` 可设置 `threshold_ratio`、`retain_ratio`、`headroom_tokens`、`max_tokens`。默认阈值为上下文容量的 80%，保留最近部分，压缩输出最多 8192 token。升级不兼容旧 DSH 运行目录或旧对话，需要使用新的运行目录和会话。

## 可选音乐分析模型

默认安装不包含 MuScriptor 或 MOSS。填写相应 checkpoint、device 与可选已有 python 后，显式安装：

```bash
./scripts/setup_env.sh --models muscriptor moss_music --config /path/to/local.json
./run --config config/profiles/music-perception.json models start
```

两个模型均只分析已选择的最多 30 秒片段，不使用 PE，不生成音频。MuScriptor 固定官方 commit 与 Python 3.10.21 环境锁，接受本地 muscriptor-large/model.safetensors；当前已用权重的下载 revision 未知，来源保持 null。MOSS 使用官方 OpenMOSS SGLang moss-audio 分支、Python 3.12.15 环境和 BF16，不使用量化、CPU offload 或通用 AutoModel 替代加载。完整来源、下载镜像/tmux 示例和唯一依赖检查例外见 [MOSS](moss-music.md)。环境复用只检查，不修改既有环境。

每个模型有独立安装事实、服务地址和运行日志。共享依赖只读，项目插件编译目录、installation.json、服务状态及输出始终归各工作树所有。不能把已删除的临时工作树作为依赖来源，也不能链接整个 .runtime。安装和 doctor 的通过仅说明资源与配置满足运行条件，准确性及单卡能力须依据[实际验证](music-perception-validation.md)。
