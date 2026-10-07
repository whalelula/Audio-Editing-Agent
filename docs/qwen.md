# Qwen 后端选择

默认使用另一台服务器部署的 Qwen3-Omni Thinker。原有官方 [Qwen-MM-Plugins API 插件](https://github.com/QwenLM/Qwen-MM-Plugins) 完整保留，通过配置显式切换。一次 agent 任务统一使用同一后端，不由 LLM 临时选择，也不在失败时自动切回云端。

## 配置

下面配置可以合并到 `config/local.json`，或作为 `--config` 的覆盖文件：

```json
{
  "qwen": {
    "provider": "remote",
    "window_seconds": 60,
    "max_inline_bytes": 7000000,
    "total_timeout_seconds": 600,
    "remote": {
      "base_url": "http://127.0.0.1:18001/v1",
      "model": "Qwen3Omni-Instruct",
      "timeout_seconds": 300,
      "max_tokens": 4096,
      "max_request_audio_seconds": 60
    },
    "cloud": {
      "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
      "model": "qwen3.8-omni-flash",
      "api_key_env": "DASHSCOPE_API_KEY",
      "timeout_seconds": 120,
      "max_tokens": 4096,
      "max_retries": 2
    }
  }
}
```

切回云端只需设置 `qwen.provider` 为 `cloud`，并配置该后端密钥。`api_key_file` 也放在 `qwen.cloud` 内，路径相对于填写它的配置文件；无需在代码中写本机密钥位置。远端服务不需要 HTTP 密钥，不读取云端凭据文件。DeepSeek 的配置独立保留。

旧的平铺 `qwen.model/base_url/api_key_env/api_key_file/timeout_seconds/max_tokens/max_retries/audio_raw_b64` 等连接选项必须移入对应后端，旧格式明确报错，不隐式猜测要调用谁。`DASHSCOPE_BASE_URL` 和 `QWEN_MM_API_OMNI_MODEL` 只覆盖 cloud 默认值，本机配置和显式覆盖文件仍优先。未知 provider 报错。

官方插件固定版本仍是 `qwen-mm-plugins-api-v1.1.2`，提交 `bec91822b7682d700a9156cba80fe4eac4740dbf`；Python 包版本为 `1.1.5`。选择 cloud 时保留官方媒体格式、描述温度、网络重试、评审 JSON 解析及修复行为，支持其 `audio_raw_b64` 选项。

## 独立 SSH 通道

agent 不建立、重连或关闭 SSH 通道。以当前部署为例，在独立终端或 tmux 会话运行：

```bash
ssh -N -T \
  -L 127.0.0.1:18001:127.0.0.1:8001 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  zhangjunan@10.26.1.188
```

主机、用户名和端口按实际部署修改；它们不是 Python 代码中的固定路径。首次 SSH 主机信任和登录由操作者处理，agent 不修改认证配置。

```bash
curl --noproxy '*' http://127.0.0.1:18001/v1/models
./run doctor
```

doctor 主动检查远端 `/models` 是否可访问、是否提供配置模型。错误会指出检查独立通道；不启动模型下载或收费 API。任务启动不检查 Qwen，实际问答、转录或评审时才连接服务并按需读取凭据。远端 HTTP 客户端不使用环境中的代理设置，也不发送 Authorization 密钥。

## 共用功能与范围

`QwenPerception` 和 `BoundedQwenPerception` 接收上述整个 `qwen` 配置段，提供以下内部接口，对外工具见 [omni-lens](omni-lens.md)：

- `listen(path, question)`：回答针对音频的具体问题，返回各窗口回答与覆盖范围。
- `review(path, criteria, reference_path=None)`：自由评审单段音频或比较两段音频，不承担任务完成判定。
- `transcribe(path)`：返回原语言逐字文本，供 AuK PE 使用；空语音用既有规则处理。

LLM 通过 omni-lens 按需理解原音频、中间资产或导出结果。AuK PE 自动转录实际输入或声音参考，复用公开转录工具的缓存。修正次数与先评审才能重试的限制已删除；总调用预算和超时保留。默认 skill 指导最终交付前调用完整任务评审。

所有音频请求使用完整编码的浮点 WAV，不归一化，不压缩成 MP3。远端发送一个 `audio_url`，以 `data:audio/wav;base64,...` 承载文件字节，而非发送调用机器的文件路径；使用非流式 Chat Completions 文字返回。运行配置、环境记录、感知结果及 AuK 转写来源记录所选 provider/model。

当前部署的远端服务每次**实际上传总长最多 60 秒**，默认配置按此限制。分析和转写完整分窗，原始文件可以超过 60 秒。编辑评审把 A、1 秒静音、B 拼在一个文件中，因此每侧最多 29.5 秒，且仍受文件字节预算约束。所有窗口完整覆盖输入，不截尾。时间不同的尾部只在比较副本补零，仍记录真实长度。

TTS 使用同一个 `review` 接口，由 criteria 明确逐字内容、声音身份等检查要求；声音参考不自动成为保留原话、背景或时长的要求。cloud 使用所配置的窗口和字节预算。

当前远端上下文总预算为 8192 tokens。`max_tokens` 是输出上限，不代表额外拥有这些上下文；上下文不足、输出 `finish_reason=length`、空结果或异常结束不能作为有效完成，不自动截断提示词或音频。

评审 JSON 若只有语法格式错误，最多进行一次纯文本格式修复，不重新发送音频；仍需通过原有结构与一致性校验。缺字段、错误时间或矛盾结论不会靠补造信息变成通过。remote/cloud 共用评审解析与校验规则。

## 超时与批量任务

远端单次请求默认 300 秒，不自动重发网络失败请求；云端默认 120 秒，保留官方网络重试。一次完整操作的总时限默认 600 秒，包含所有窗口和格式修复。独立 Qwen 进程在超时/取消时终止；评审返回 judge_error，由 LLM 判断后续操作，代码不自动重新生成音频。

第一版一次运行一个 agent 任务，批量实验逐条执行；没有新增跨任务队列。服务仅返回文字，不负责 AuK 的语音生成。

连接选择与评审行为的自动检查见 [test_qwen_router.py](../tests/test_qwen_router.py) 和 [test_perception.py](../tests/test_perception.py)。原实验报告未包含在当前仓库中；这些自动检查不替代真实调用记录，也不证明新旧模型的音质判断完全一致。
