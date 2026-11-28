# Qwen 与 MOSS 听评服务

听评需要两个独立服务。Qwen3-Omni 接收带音频的 Chat Completions 请求，MOSS-Audio Thinking 接收本项目的 `/review` 请求。MOSS-Transcribe-Diarize 负责正式转录，使用单独的模型和服务。

| 服务 | 客户端配置 | 默认地址 |
| --- | --- | --- |
| Qwen3-Omni | `qwen.remote.base_url`、`qwen.remote.model` | `http://127.0.0.1:18001/v1` |
| MOSS-Audio Thinking | `loop.experts.moss.endpoint` | `http://127.0.0.1:18009/review` |
| MOSS-Transcribe-Diarize | `moss_transcribe.service_url` | `http://127.0.0.1:18008` |

## Qwen 接入

在 `config/local.json` 的 `qwen.remote` 中填写 Qwen 服务地址和模型名。同机服务和托管 API 使用同一个配置项，Qwen 的位置独立于其余音频模型。

### 在自己的 GPU 上部署 Qwen

服务须接受原生音频，一次比较需要在同一请求中区分参考和候选。使用 Hugging Face 的 Qwen3-Omni-30B-A3B-Instruct 权重、支持该模型的 vLLM 环境和模型自带的多模态会话模板。将对外提供的模型名与 `qwen.remote.model` 对齐。仓库包含 [vLLM 环境锁](../deployment/image/locks/qwen3_omni.lock)和[服务启动参数](../deployment/services/node.py)。

在上述环境中设置 `QWEN_MODEL_DIR` 为权重目录，并为张量并行选择两张可见 GPU。例如：

```bash
python -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port 18001 --model "$QWEN_MODEL_DIR" \
  --served-model-name Qwen3Omni-Instruct --tensor-parallel-size 2 \
  --max-model-len 65536 --limit-mm-per-prompt '{"audio":3}'
```

`qwen.remote.max_tokens` 限制每次回复长度，`temperature` 和 `text_temperature` 分别控制结构化与自由文本回答。可用 `curl http://127.0.0.1:18001/v1/models` 核对模型名。

### 调用已有 Qwen API

将服务商提供的 API 基础地址和模型名填入 `config/local.json`。下面以需要 Bearer 密钥的服务为例。`api_key_env` 填环境变量名，运行 Agent 时将自己的密钥设置在该变量中。免鉴权服务可省略这个字段。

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

服务需要接受 `POST /chat/completions`。音频通过 `audio_url` 字段以 Base64 WAV 传入。听评可能在同一请求中发送参考和候选两段音频，并通过 `response_format` 的 `json_schema` 模式请求非流式文本结果。连接检查使用 `GET /models` 核对模型名。

## 准备 MOSS-Audio Thinking

按 [OpenMOSS/MOSS-Audio 官方安装说明](https://github.com/OpenMOSS/MOSS-Audio) 准备 [MOSS-Audio-8B-Thinking 权重](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Thinking)、对应源码和模型环境，其中可导入 `src.modeling_moss_audio`、`src.processing_moss_audio`，并能执行 `ffmpeg`。本项目提供听评 HTTP 服务。创建自己的 JSON 配置，例如：

```json
{
  "expert": "moss",
  "model_path": "/path/to/MOSS-Audio-8B-Thinking",
  "port": 18009
}
```

在项目根目录使用该模型环境的 Python，将官方源码根目录加入 `PYTHONPATH`，并选择可用 GPU：

```bash
PYTHONPATH="$MOSS_AUDIO_SOURCE:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES=0 \
  python -m speech_agent.perception.expert_service --config /path/to/moss-expert.json
```

在另一终端运行 `curl http://127.0.0.1:18009/health` 可检查就绪状态。服务只监听回环地址。远端部署时，客户端配置需使用自己可达的端点。MOSS 的输出长度和温度等由 `loop.experts.moss.generation` 设置。默认值见[项目配置](../config/default.json)。

## v2.0 如何使用听评

worker 在支持的编辑或生成工具上可附加 `perception`，写明要听的问题、条件及试听起止时间。MOSS 描述所听内容，Qwen 结合原文、同一段声音和任务要求作出判断。前评决定是否放行或在请求授权范围内修参；后评听实际候选，独立于本次前评记录。影响编辑位置的分歧需要用同一问题逐段复听。

数值操作可在工程内用 Python 验证。SAM 的候选由 CLAP 和 SAM Judge 评分，正式转录直接执行。另有独立听评工具 `ask_listener_experts`。详见[角色与技能](sound-editing-superpowers.md)。
