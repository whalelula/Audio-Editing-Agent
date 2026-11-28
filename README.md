# Speech Editing Agent v2.0

用自然语言说明要对录音做什么，Agent 会保存处理后的 WAV 和任务报告。下面的示例把三声敲击的录音调到原来的一半幅度。

## 安装

在 Linux x86_64 上准备 Conda、Git 和支持用户命名空间的 Bubblewrap（`bwrap`）。从源码包解压后进入项目目录，或直接检出发布分支：

```bash
git clone --branch v2.0-share --single-branch https://github.com/FEAfeatherTHER/editing-agent.git
cd editing-agent
```

在项目根目录安装基础环境：

```bash
./scripts/setup_env.sh --base-only
```

示例用 DeepSeek 解释指令，用本地 Python 处理波形，只需基础环境和自己的 DeepSeek API 密钥，无需 GPU 或模型权重。运行前将密钥设置在环境变量 `DEEPSEEK_API_KEY` 中。使用兼容的推理服务时，可通过 `DSH_BASE_URL` 和 `DSH_MODEL` 指定接口和模型。

## 单条示例

[task.json](example/task.json) 给出输入、指令、运行配置和输出目录。随附的 [input.wav](example/input.wav) 是 2 秒、16 kHz 的单声道合成敲击声。

```bash
python3 scripts/run_example.py example/task.json
```

完成后，`runs/half-gain/output.wav` 是处理后的录音，`runs/half-gain/report.json` 记录任务状态。三声敲击的幅度应减半，时长和采样率应保持不变。

换用自己的录音时，修改 JSON 的 `audio` 和 `instruction`。文件路径都相对于 JSON 所在目录。每次运行请选择新的或空的 `output_dir`。`config` 指向本次任务的工具配置，随例配置适合数值波形处理。

## 模型部署

- **同机 GPU**：从 [local.example.json](config/local.example.json) 创建 `config/local.json`，填写权重、设备和启用的模型。运行 `./scripts/setup_env.sh` 安装模型环境，再用 `./run models start` 加载。见[安装与权重](docs/installation.md)。
- **自备远端 GPU**：部署兼容的模型服务，用 SSH 将服务端口转发到本机。在客户端配置 `model_services.mode` 为 `remote`，并提供与服务实例对应的连接清单。见[模型服务说明](docs/model-services.md)。

**Qwen 听评**可使用自己 GPU 上的模型或支持音频输入的兼容 API。见[听评配置](docs/qwen.md)。

## 发布包

在仓库根目录导出当前提交：

```bash
git archive --format=tar.gz --prefix=editing-agent-v2.0-share/ \
  --output=../editing-agent-v2.0-share.tar.gz HEAD
```
