# Qwen 与 MOSS 听评

Qwen 可以在自己的 GPU 上运行，也可以使用支持音频的兼容 API。两种方式都在 `config/local.json` 设置 `qwen.remote.base_url` 和 `qwen.remote.model`。服务需支持 `GET /models` 和 `POST /chat/completions`，接受 Base64 WAV 的 `audio_url`，并支持结构化 JSON 回复。比较任务会在同一请求中发送参考和候选两段音频。

**自备 Qwen。** 使用对应的 [Conda](../dependencies/environments/qwen3_omni.conda.lock) 和 [pip](../dependencies/environments/qwen3_omni.lock) 依赖，将 `QWEN_MODEL_DIR` 指向完整 Instruct 权重。以下示例使用两张可见 GPU 和默认客户端地址 `http://127.0.0.1:18001/v1`。

```bash
python -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port 18001 --model "$QWEN_MODEL_DIR" \
  --served-model-name Qwen3Omni-Instruct --tensor-parallel-size 2 \
  --max-model-len 65536 --limit-mm-per-prompt '{"audio":3}'
```

**兼容 API。** 填写服务商实际提供的地址和模型名。需要 Bearer 凭据时，将密钥放入 `api_key_env` 指定的环境变量；免鉴权服务可省略该字段。

```json
{
  "qwen": {
    "remote": {
      "base_url": "https://api.example.com/v1",
      "model": "your-qwen-audio-model",
      "api_key_env": "QWEN_API_KEY"
    }
  }
}
```

**MOSS 听评。** 使用 [MOSS-Audio 源码](https://github.com/OpenMOSS/MOSS-Audio)和 [MOSS-Audio-8B-Thinking 权重](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Thinking) 准备模型环境及 FFmpeg。创建如下服务配置，将 `model_path` 替换为权重目录。

```json
{"expert": "moss", "model_path": "/path/to/MOSS-Audio-8B-Thinking", "port": 18009}
```

从项目根目录用该环境启动服务。`MOSS_AUDIO_SOURCE` 是官方源码根目录。Agent 通过 `loop.experts.moss.endpoint` 访问 `http://127.0.0.1:18009/review`。正式转录另用 MOSS-Transcribe-Diarize。

```bash
PYTHONPATH="$MOSS_AUDIO_SOURCE:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES=0 \
  python -m speech_agent.perception.expert_service --config /path/to/moss-expert.json
```
