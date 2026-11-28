# 安装、权重与配置

同机 GPU 部署时，复制 [local.example.json](../config/local.example.json) 为 `config/local.json`，将模板中的路径替换为自己的绝对路径，或设置其中引用的环境变量。设备按当前进程可见的 GPU 编号填写。按任务设置 `model_services.enabled`。可运行的单条任务见 [README](../README.md#单条示例)，云端 GPU 的 SSH 接入见[模型部署](../README.md#模型部署)。

## 安装内容

`setup_env.sh` 接受 `--config`、`--env-root`、`--runtime`。运行目录按显式 `--runtime`、`dsh.runtime_dir`、已记录目录、默认 `.runtime` 选择；参数与显式配置冲突时立即报错。环境根目录按 `--env-root`、当前项目已记录位置、首次 Conda 默认目录选择。主环境、模型环境和 Node 工具环境各自独立；Conda/PyPI 包使用清华镜像。模型源码从官方 HTTPS 仓库获取完整固定 commit；DSH 使用官方 npm 发布的 `@deepseek-ai/dsh@0.2.0-rc.2` 及同版本运行包，安装在独立的 `packages/dsh-0.2.0-rc.2` 目录。启动使用发布包中的编译文件，不修改官方源码。成功的 `installation.json` 是主环境、模型环境、源码及工具位置的共同依据；启动前检查模型源码、DSH 发布包及工具版本。Python 环境路径由安装记录保存；模型源码始终从项目指定目录加载。

工程 Python 通过 Linux `bwrap`（Bubblewrap）在隔离环境中运行，复用安装记录中主环境的 NumPy、SciPy、soundfile。主机需支持 `bwrap` 的 namespace 隔离。每次脚本的默认时限为 120 秒，可用 `limits.python_timeout_seconds` 配置。音频处理和渲染继续使用安装记录指定的 FFmpeg。

已有工作树只更新插件或角色 Markdown 时，在仓库根目录执行以下命令。使用当前工作树的安装记录读取 Node 和官方包目录。下面使用默认 runtime，使用其他 runtime 时替换 `installation_record` 的值。

```bash
installation_record=.runtime/installation.json
node_bin=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["dsh"]["node_path"])' "$installation_record")
dsh_root=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["dsh"]["source_dir"])' "$installation_record")
"$node_bin" dsh_plugins/typecheck.mjs "$dsh_root"
"$node_bin" dsh_plugins/build.mjs "$dsh_root/project-python"
```

默认 `./run` 从 `<dsh.source_dir>/project-python/audio-plugins` 加载编译后的插件和两套角色资源。显式配置的 `dsh.bundle_dir` 直接指向含 `package.json`、`cordis.patch.yml`、`lib/` 和 `roles/` 的包目录。修改或重建插件后，重新启动 run 或 chat 即可加载。官方 npm 包、已有音频工程和云端模型服务可继续使用。

默认安装基础运行环境与 `model_services.enabled` 中的模型（当前默认清单见 [default.json](../config/default.json)）。`--base-only` 仅安装基础环境；`--models sam auk` 显式选择模型，可使用 registry 中的任意名称。重复执行基础或部分模型安装会保留其他已安装模型的记录。未安装且未启用的模型不影响基础功能；选择未安装模型时明确报错并给出安装命令，不自动安装。

普通首次安装不要求权重或 API 密钥已经到位。安装完成后填写本机配置，设置 `DEEPSEEK_API_KEY`，运行 `./run models start` 加载本地模型，再运行 `./run doctor`。缺权重与安装失败是不同状态；doctor 返回非零并列出具体缺项，不代表安装程序需要下载权重。

`auk.python` / `sam.python` 是复用现有 Conda 环境的可选设置：检查 Python、所有必需包和 VCS commit，额外安装的包可以保留；不一致时报告差异，不执行 pip 修改。新用户不填这些项，由安装程序创建环境。

源码目录被修改时拒绝复用。安装失败不会发布成功记录；创建前保存在环境目录外的记录用于确认管理归属，可以再次执行同一命令完成本安装器创建的残缺环境。没有此记录的未知目录会被保留并报错。项目迁移后不要复制 Conda 环境，重新执行安装以生成当前路径；已有环境可按上述方式显式复用。

配置只保存运行参数，提示文本位于 `resources/prompts/`，源码与环境锁定位于 `dependencies/`。版本不可通过配置覆盖；输出源码版本来自锁定并检查过的源码，权重版本只有在实际文件的本地下载记录匹配锁定版本时才填写，缺少记录时为未知。

## 权重

本版本不自动下载权重。按模型发布方要求取得文件后，填写本机路径：

| 模型 | 来源 / 已验证版本 | 本地文件 |
| --- | --- | --- |
| AuK base | https://huggingface.co/tencent/AuK | config.yaml、auk_base.safetensors、vae.safetensors 同目录 |
| AuK 文本/音频编码器 | https://huggingface.co/Qwen/Qwen2.5-Omni-3B | 完整 snapshot，含 tokenizer、配置及全部分片 |
| SAM large | https://huggingface.co/facebook/sam-audio-large/tree/5f2cd3a9471a08c7282c06036be6893e18de8b70 | config.json、checkpoint.pt |
| SAM judge | https://huggingface.co/facebook/sam-audio-judge/tree/cd52eb977697cc0b25d4ecd309a88d4af46223ee | config.json、checkpoint.pt、tokenizer 文件 |
| T5 base | https://huggingface.co/google-t5/t5-base/tree/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 | config.json、模型权重、tokenizer.json 或 spiece.model |
| SAM 时间定位 | https://huggingface.co/facebook/pe-a-frame-large/tree/40187271298f84e2966d4518c88dde698540c9ad | `perception_models` 分支；config.json、model.safetensors、preprocessor_config.json、tokenizer 文件 |


v2.0 默认开启自动时间定位，逐个生成 8 个候选，按 `5 × CLAP + JudgeOverall` 选优。除 SAM、T5 和 judge 外，还需 pe-a-frame-large、CLAP 权重及包含 roberta-base 的 Hugging Face 缓存；配置字段见 [本地配置示例](../config/local.example.json)。模型默认离线加载。Qwen 听评服务和 AuK 的本地 Qwen2.5 编码器是两套独立资源。

SAM 的固定官方 PEAudioFrame 加载器在线下载时指定 `revision="perception_models"`，但本地目录会直接读取文件。默认 `main` 分支是 Transformers 格式，不能用于此加载器；必须从上表同一 snapshot 获取配置与权重。`doctor` 检查配置格式和加载器要求的准确文件名，不通过重命名参数、关闭时间定位或修改模型环境绕过不兼容。

### 转录和听评权重

转录模型的 `moss_transcribe.checkpoint` 指向 [OpenMOSS-Team/MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) 的完整权重、配置与处理器。配置 GPU 后可运行 `./run models start --engine moss_transcribe`。MOSS-Audio Thinking 与 Qwen3-Omni 需分别启动，见[听评服务](qwen.md)。

### SAM 评分资源

SAM 的 CLAP 评分需要 `630k-best.pt` 和完整的 `roberta-base` 模型与 tokenizer。将后者保存在 `sam.hf_cache` 所指的 Hugging Face Hub 缓存中，将 `sam.clap_checkpoint` 指向该权重文件。

## 环境细节

- Conda 主环境固定 Python 3.11.16，AuK 3.10.21，SAM 3.11.16。
- SAM 的 `torchcodec` 需要 FFmpeg 7.1.1 共享库；独立 DSP FFmpeg 可执行文件不能替代这些库。
- `decord 0.6.0` 的发布 wheel 内部标签有误；安装脚本仅在新建/托管 SAM 环境中修正其安装元数据，代码和二进制不变。复用环境不被修改。
- DSP 使用固定 FFmpeg 7.0.2 Linux 构建，包含 Rubber Band；安装时执行实际滤镜测试。Node 固定 24.19.0；DSH 使用该环境的 npm 安装，验证版本、CLI 和原生扩展后才保存安装记录。重复安装复用已验证目录；损坏目录被保留并报错，需另选运行目录。
- GPU 配置是当前进程可见的编号；doctor 检查编号是否存在，但无法保证其他作业不会随后占用显存。
- `.runtime`、`config/local.json`、权重、输出、日志不纳入 Git；共享模板不包含个人路径或密钥。

## 验证

先配置 model_services.enabled。run/chat 会自动准备选中的模型；需要跨多次运行保留服务时，使用 `./run models start` 预先启动。`./run doctor` 不调用付费 API、不加载大模型权重；检查模型服务连接、配置一致性、完整资产文件、实际源码版本、依赖和 import、GPU 编号及 FFmpeg 滤镜。模型服务启动不依赖 Qwen 连接；AuK 服务需要 DeepSeek 凭据供 PE 使用。

真实推理使用统一入口，省略 `--engine` 选择 enabled，`--engine all` 选择全部注册模型：

```bash
./run models validate --engine all --audio /path/test.wav --device cuda:5 \
  --output-dir .runtime/validation/models-new
```

示例设备须按当前 GPU 空闲情况调整。无需预先启动服务；命令顺序建立私有实例，执行真实推理和生命周期检查，退出仅停止本次自有实例。AuK 使用真实 Qwen 转录，需要提示词增强的模型调用 DeepSeek。输出和日志保留，旧诊断目录不会覆盖。详见 [验证说明](model-validation.md)。

## DSH 主 agent 配置

`dsh.base_url` 在本分支默认连接 `https://api.deepseek.com/anthropic`，`dsh.max_tokens` 默认 32768。`dsh.api_key_env` 默认 `DEEPSEEK_API_KEY`，可通过 `dsh.api_key_file` 指定密钥文件；允许与 PE 共享密钥，但模型和接口地址各自配置。

设置优先级为默认配置、环境变量、`config/local.json`、显式配置文件。主 agent 的环境变量为 `DSH_MODEL`、`DSH_BASE_URL`、`DSH_API_KEY_ENV`、`DSH_MAX_TOKENS`；`DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL` 仅控制 PE。密钥内容不写入运行配置或日志。

DSH 自动压缩长对话，`dsh.compaction` 可设置 `threshold_ratio`、`retain_ratio`、`headroom_tokens`、`max_tokens`。默认阈值为上下文容量的 80%，保留最近部分，压缩输出最多 8192 token。升级不兼容旧 DSH 运行目录或旧对话，需要使用新的运行目录和会话。
