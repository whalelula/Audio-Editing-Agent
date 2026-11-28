# 安装与权重

在 Linux x86_64 上准备 Conda、Git 和支持用户命名空间的 Bubblewrap（`bwrap`）。基础安装会准备 Python、DSH、Node 和 FFmpeg。波形示例只需基础环境与 `DEEPSEEK_API_KEY`；本地模型推理另需兼容的 NVIDIA 驱动及权重。

```bash
./scripts/setup_env.sh --base-only
```

在 GPU 机器上复制 [local.example.json](../config/local.example.json) 为 `config/local.json`，设置 `model_services.enabled`，填写所选模型的权重路径和可见 GPU 编号，再运行 `./scripts/setup_env.sh`。安装器按该清单创建模型环境；`--env-root` 可指定 Conda 环境根目录。相对路径以填写该值的配置文件为基准。

| 模型 | 要准备的文件 |
| --- | --- |
| AuK | `config.yaml`、`auk_base.safetensors` 和 `vae.safetensors` 放在同一目录，另提供完整 Qwen2.5-Omni-3B 目录。[AuK](https://huggingface.co/tencent/AuK) · [编码器](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) |
| SAM | 完整 SAM、T5、Judge 与时间定位权重，CLAP 的 `630k-best.pt`，以及含完整 `roberta-base` 的 Hugging Face Hub 缓存。时间定位使用 `perception_models` 版本。[SAM](https://huggingface.co/facebook/sam-audio-large) · [T5](https://huggingface.co/google-t5/t5-base) · [Judge](https://huggingface.co/facebook/sam-audio-judge) · [时间定位权重](https://huggingface.co/facebook/pe-a-frame-large/tree/40187271298f84e2966d4518c88dde698540c9ad) |
| MOSS 转录 | 将 `moss_transcribe.checkpoint` 指向包含权重、配置和处理器的完整目录。[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize/tree/10304d926740cf5a5cee05a268086e3265197910) |

安装完成后，按[模型服务说明](model-services.md)启动所选服务。Qwen 与 MOSS 听评服务的准备方法见[听评配置](qwen.md)。
