# Speech Editing Agent v2.0

使用自然语言编辑、生成、分离和转录音频。DeepSeek router 维护最终播放列表，DeepSeek worker 在独立工程中处理指定素材。多附件任务将用户的附件编号对应到实际素材 ID，worker 按编号区分待编辑音频和参考音频。

| 任务 | v2.0 使用的工具 |
| --- | --- |
| 音量、裁切、淡化、混音、波形测量 | `run_python` 操作工程内的 AudioClip 和 Playlist |
| 语音编辑与合成 | AuK，涉及音源或声音参考时先用 MOSS-Transcribe-Diarize 转录 |
| 音乐和音效编辑、生成 | Stable Audio 3、ACE-Step 1.5 |
| 声源分离 | SAM-Audio 用 CLAP 和 SAM Judge 选择一对目标音与剩余音，ACE-Step 可提取音乐声部 |
| 听音描述和候选评估 | MOSS-Audio Thinking 和 Qwen3-Omni 分别提供听到的证据和判断 |

worker 可按任务读取 16 个编辑与生成专题。支持听评的模型动作可在执行前检查来源、执行后独立判断候选。正式转录直接执行。需要定位切点且两位专家意见不同时，worker 用同一问题逐段复听。参见[角色与技能](docs/sound-editing-superpowers.md)。

## 本地安装

从 `codex/v2.0-collaborator` 分支取得源码，在 Linux x86_64（glibc ≥ 2.28）仓库根目录运行。需要 Conda、Git、支持用户命名空间的 Bubblewrap（`bwrap`）。本地模型推理另需支持相应 CUDA 运行库的 NVIDIA 驱动和显存。

1. 复制示例为 `config/local.json`，填写自己的权重目录、可见 GPU 和所需模型。默认在本地加载 SAM、AuK、Stable Audio、ACE-Step 和 MOSS Transcribe。各模型文件清单见[安装与权重](docs/installation.md)。
2. 将自己的 DeepSeek API 密钥设为 `DEEPSEEK_API_KEY`。router、worker 和提示词增强使用的模型名及端点可在配置中调整。
3. 如需听评，准备提供音频问答的 Qwen3-Omni 和 MOSS-Audio Thinking 服务。两者独立于上述五个模型，端点和启动方法见[听评服务](docs/qwen.md)。

```bash
cp config/local.example.json config/local.json
# 在编辑器中调整 config/local.json 的路径、设备和启用的模型
./scripts/setup_env.sh
./run models start
./run doctor
```

`setup_env.sh` 安装固定版本的运行环境并编译角色和插件。主环境、模型环境和工具路径写入安装记录，权重需另行准备。`./run models stop` 释放预启动的本地模型。使用已有模型服务器时，只安装 Agent 基础环境，填写自己的服务清单，见[远端部署与打包](docs/cloud-services.md)。

## 运行示例

```bash
./run run --audio input.wav \
  --instruction '将整段音量降到原来的一半' \
  --output-dir runs/volume-001

./run chat
./run render --project runs/volume-001
```

单次任务的输出目录应不存在或为空。`report.json` 给出完成状态，音频编辑成功后在 `output.wav` 取得当前播放列表的导出。`project.json`、`assets/` 和 `turns/` 保存工程、候选和每轮记录。纯分析任务可以仅返回文字。`render` 可从已有工程离线重新导出。多轮操作和独立会话见[会话说明](docs/sessions.md)。

## 发布包

当前分支的提交可以直接导出为源码包。在本地检出该分支后，从仓库根目录执行：

```bash
git archive --format=tar.gz --prefix=editing-agent-v2.0/ \
  --output=../editing-agent-v2.0.tar.gz HEAD
```

源码包包含安装器、依赖版本、模型适配、角色技能、测试及部署工具。模型权重、API 密钥和运行环境由部署者准备。服务代码包与镜像构建目录分别有独立入口，见[远端部署与打包](docs/cloud-services.md)。

## 更多用法

- [工程模型和 Python API](docs/architecture.md)
- [模型服务命令与生命周期](docs/model-services.md)
- [DSH 角色、工具与配置](docs/dsh.md)
- [使用真实权重验证模型](docs/model-validation.md)
- [MMAE 单条运行](docs/mmae-one.md)和 [Track 2 整批运行](docs/track2-inference.md)
