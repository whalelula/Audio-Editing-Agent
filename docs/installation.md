# 安装、配置与迁移

## 安装内容

`setup_env.sh` 接受 `--config`、`--env-root`、`--runtime`。运行目录按显式 `--runtime`、`dsh.runtime_dir`、已记录目录、默认 `.runtime` 选择；参数与显式配置冲突时立即报错。环境根目录按 `--env-root`、当前项目已记录位置、首次 Conda 默认目录选择。主环境、模型环境和 Node 工具环境各自独立；Conda/PyPI 包使用清华镜像。运行源码从官方 HTTPS 仓库获取完整固定 commit，不读取邻近项目或个人 fork。成功的 `installation.json` 是主环境、模型环境、源码及工具位置的共同依据；启动前检查实际源码和工具版本。Python 环境路径由安装记录保存；模型源码始终从项目指定目录加载。

普通首次安装不要求权重或 API 密钥已经到位。安装完成后填写本机配置，再执行 `./run doctor`。缺权重与安装失败是不同状态；doctor 返回非零并列出具体缺项，不代表安装程序需要下载权重。

`auk.python` / `sam.python` 是复用现有 Conda 环境的可选设置：检查 Python、所有必需包和 VCS commit，额外安装的包可以保留；不一致时报告差异，不执行 pip 修改。新用户不填这两项，由安装程序创建环境。当前服务器的原有模型 Python 和私人权重位置已迁入忽略提交的本机配置。

源码目录被修改时拒绝复用。安装失败不会发布成功记录；创建前保存在环境目录外的记录用于确认管理归属，可以再次执行同一命令完成本安装器创建的残缺环境。没有此记录的未知目录会被保留并报错。项目迁移后不要复制 Conda 环境，重新执行安装以生成当前路径；已有环境可按上述方式显式复用。

## 权重

本版本不自动下载权重。按模型发布方要求取得文件后，填写本机路径：

| 模型 | 来源 / 已验证版本 | 本地文件 |
| --- | --- | --- |
| AuK base | https://huggingface.co/tencent/AuK | config.yaml、auk_base.safetensors、vae.safetensors 同目录 |
| AuK 文本/音频编码器 | https://huggingface.co/Qwen/Qwen2.5-Omni-3B | 完整 snapshot，含 tokenizer、配置及全部分片 |
| SAM large | https://huggingface.co/facebook/sam-audio-large/tree/5f2cd3a9471a08c7282c06036be6893e18de8b70 | config.json、checkpoint.pt |
| SAM judge | https://huggingface.co/facebook/sam-audio-judge/tree/cd52eb977697cc0b25d4ecd309a88d4af46223ee | config.json、checkpoint.pt、tokenizer 文件 |
| T5 base | https://huggingface.co/google-t5/t5-base/tree/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 | config.json、模型权重、tokenizer.json 或 spiece.model |

当前 AuK 和 Qwen2.5 本机下载未保留可核实的 snapshot revision，因此不编造权重 commit；上述两个目录由用户提供，运行记录保存其配置路径。软件源码与依赖锁不等于任意权重或云 API 的结果保证。

V1 默认开启自动时间定位，逐个生成 8 个候选，按 `5 × CLAP + JudgeOverall` 选优。除 SAM、T5 和 judge 外，还需 pe-a-frame-large、CLAP 权重及包含 roberta-base 的 Hugging Face 缓存；配置字段见 [README](../README.md#配置与凭据)。模型默认离线加载。云端 Qwen API 和 AuK 的本地 Qwen2.5 编码器是两套独立资源。

## 环境细节

- Conda 主环境固定 Python 3.11.16，AuK 3.10.21，SAM 3.11.16。
- SAM 的 `torchcodec` 需要 FFmpeg 7.1.1 共享库；独立 DSP FFmpeg 可执行文件不能替代这些库。
- `decord 0.6.0` 的发布 wheel 内部标签有误；安装脚本仅在新建/托管 SAM 环境中修正其安装元数据，代码和二进制不变。复用环境不被修改。
- DSP 使用固定 FFmpeg 7.0.2 Linux 构建，包含 Rubber Band；安装时执行实际滤镜测试。Node 固定 24.19.0，pnpm 固定 11.7.0。
- GPU 配置是当前进程可见的编号；doctor 检查编号是否存在，但无法保证其他作业不会随后占用显存。
- `.runtime`、`config/local.json`、权重、输出、日志不纳入 Git；共享模板不包含个人路径或密钥。

## 验证

`./run doctor` 不调用付费 API、不加载大模型权重；检查完整资产文件、实际源码版本、依赖和 import、GPU 编号及 FFmpeg 滤镜。

真实模型检查使用当前主环境 Python：

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python scripts/smoke_engines.py --audio /path/test.wav --engine all --output-dir .runtime/smoke-new
```

加 `--live-pe` 会调用配置中的 Qwen 和 DeepSeek。正常 agent 任务仍通过 `./run run` 验证。

## 旧设置清理

独立 dsh 命令、`--credentials-dir`、`environment.yml` 已删除。密钥统一使用环境变量或 `api_key_file`，环境变量优先，支持自定义 `api_key_env`。

以下设置会明确报错，请从用户配置中删除：`auk.repo`、`sam.repo`、`dsh.source_dir`、`dsh.node_path`、`dsp.ffmpeg_path`、`dsh.model`、`deepseek.api_key`、`qwen.api_key`。模型名统一为 `deepseek.model`；源码和工具由安装器提供。也需要取消旧环境变量 `SPEECH_AGENT_ENV_ROOT`、`SPEECH_AGENT_NODE`，改用安装参数选择位置。

升级后执行一次 `./scripts/setup_env.sh` 更新安装记录。记录缺失、格式损坏或项目迁移后必须重新安装；没有自动寻找同名环境或系统工具的替代行为。显式 `--runtime` 可以重新指定运行目录。

Qwen 默认选择远端服务，调用机不部署感知模型。原有平铺 Qwen 连接/凭据字段需移入 `qwen.cloud` 或 `qwen.remote`，通过 `qwen.provider` 显式选择。配置与独立 SSH 通道见 [Qwen 说明](qwen.md)。远端模式不要求 DASHSCOPE_API_KEY；DeepSeek 凭据仍必需。
