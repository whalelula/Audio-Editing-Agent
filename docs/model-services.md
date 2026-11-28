# 常驻模型服务

本文的启动、路径共享和单进程行为适用于本机服务。远端文件传输与客户端配置见[远端部署说明](cloud-services.md)。

separation 插件提供 `sam-separation-tool`，editing 提供 `AuK-edit-tool`，generation 提供 `AuK-generate-tool`。编辑和两种 TTS 共用同一个 AuK 服务、权重和配置；插件只区分输入用途，不按工具单独创建模型副本。Stable Audio 的两个 tools 共用第三个本机服务，ACE-Step 的三个 tools 共用第四个服务。模型服务不管理工程资产或时间线。

```bash
./run models start                     # 加载 enabled 中的模型，成功后返回
./run models status                    # 查看模型是否加载、是否忙、加载次数
./run run --audio input.wav --instruction 'Extract the speech.' --output-dir runs/task-1
./run run --audio input.wav --instruction 'Make the speech happy.' --output-dir runs/task-2
./run models stop                      # 释放 enabled 中的模型
```

三个服务命令均可加 `--engine sam|auk|stable_audio|ace_step|moss_transcribe|muscriptor|moss_music`；显式 `--engine all` 操作所有模型。单独指定模型不受 enabled 限制，方便停止之前启动的服务。使用额外配置时保持一致，例如 `./run --config config/test.json models start` 和 `./run --config config/test.json run ...`。

## 按需启用

显存有限时，在本机配置中设置：

```json
{"model_services": {"enabled": ["ace_step"]}}
```

run 和 chat 启动时加载 enabled 中的全部模型，即使对应工具被插件设置隐藏；所有模型就绪后才创建工程或显示输入提示。LLM 只看到配置允许的 tools。doctor 只检查服务，不自动启动。`run_python` 的数据分析、编排和渲染都可在 `enabled` 为空时使用。听评仍要求部署对应的专家服务。更改选择后重新启动 agent 会话，不会自动停止其他模型。当前默认配置在本地启用 SAM、AuK、Stable Audio、ACE-Step 和 MOSS Transcribe。`all-audio` 选择前四个模型，`speech` 仅选择 SAM 和 AuK。

## 配置与存活时间

服务地址分别为 `sam.service_url`、`auk.service_url`、`stable_audio.service_url`、`ace_step.service_url`，默认端口 18002、18003、18004、18005；可选 muscriptor/moss_music 分别为 18006/18007，MOSS Transcribe 的端口为 18008。服务仅监听 127.0.0.1。调用双方共享同机音频路径及 `model_services.state_dir`；默认记录位置是所选安装目录的 `model-services/`。不支持跨机器上传下载。

启动服务会立即读取权重。AuK 保持现有 GPU 放置方式；SAM、CLAP 和 Judge 提前加载，仍按既有策略在 CPU/GPU 间搬运。这里“常驻”指模型进程和已加载权重存活，不意味着 SAM 所有组件一直占用显存。不改变候选数、评分、时间定位或精度。

模型配置由服务启动时确定，调用前核对路径、设备和推理设置。配置不一致会明确报错，需停止并重新启动服务。更换凭据或 CUDA_VISIBLE_DEVICES 同样需要重启。SAM/AuK 使用原有 Conda 环境；Stable Audio 使用新增的 speech-editing-agent-stable_audio 环境和固定版本官方源码。

AuK、Stable Audio 和 ACE-Step 服务继承启动时的 DeepSeek 凭据，用于各自 PE；双层 loop 的 worker 负责先取得同一音源的 MOSS Transcribe 转录。SAM 服务无需 Qwen 或 DeepSeek。密钥不放进 HTTP 请求、结果或公开状态。

## 取消与失败

本机启动的每个模型服务只有一个进程槽位，同一模型串行计算。每个请求有独立编号；取消尚未执行的请求只取消该请求。取消正在生成的请求、模型推理超时或失败，会回收该请求使用的模型进程；服务接口继续运行，后续请求重新加载。云端多槽位服务也只回收该请求对应的副本，不影响同服务其他槽位。不会影响另一模型，也不会自动重试失败的生成。

run/chat 启动时复用配置匹配且已就绪的服务，等待正在加载的服务，并为仍存活但模型未加载的服务排队执行加载。退出时只停止本次新启动且身份仍匹配的服务；原有服务保留。会话创建、切换、恢复和分支不会再次加载模型。启动失败会清理本次已启动的服务，保留原有服务。取消和完成同时发生时，已取消的结果不导入工程；生成过程中已写入的工作文件可保留作诊断，不登记为成功资产。服务关闭会取消其未完成请求并回收模型进程。

## 日志与检查

每次服务启动产生独立目录，包含私有配置、服务日志和模型日志；旧日志保留。当前连接凭据记录仅当前用户可读，服务状态不输出凭据。安装目录及实验文件均不纳入 Git。

旧的顶层 `worker_log_dir` 不再生效，配置中出现时会要求删除；使用 `model_services.state_dir` 管理服务记录和日志位置。

结果 `metadata.service` 记录请求编号、服务实例、`slot` 槽位编号、模型进程编号、该副本累计加载次数、排队与执行时间及实际模型设置，可从项目资产追溯到服务。

`models status` 不调用 Qwen 或执行推理。`doctor` 增加服务连通和配置检查；停止的服务会导致完整检查未通过。run/chat 会自动准备服务；doctor、render 和 models status 不自动启动。启动失败、端口冲突、配置不匹配或存活服务无法连接时明确报错，不停止其他服务。启动等待包含启动锁等待时间，并显示进度；超时只取消本次排队的加载请求。

性能应分开记录启动加载、单次调用和完整 agent 任务。常驻消除了正常任务间的重复加载，不保证固定加速比例；Qwen、PE、SAM 候选生成和评分仍需计算时间。

Stable Audio 启动时加载 Medium、SAME 和 T5Gemma 到配置的设备。默认8步，保留官方分块解码；生成、变换、inpainting、continuation共用同一模型。PE规则也在启动时固定，修改后需重启服务。原始资产、候选资产及播放安排均由 agent 后端管理，模型服务只接收文件路径并返回新文件。

ACE-Step 的 2B Base、VAE、文本编码器和 1.7B 音乐 LM 在同一服务中加载并驻留。生成、编辑、声部提取共用该实例；默认不进行逐请求卸载。600 秒上限在 LM 初始化前配置，不能只修改请求时长。完整能力与输出语义见 [ACE-Step](ace-step.md)。

## 独立实际验证

`./run models validate --engine all --audio input.wav --device cuda:5 --output-dir .runtime/validation/models-new` 使用新私有目录和端口逐模型验证推理、加载复用及自有服务退出。`cuda:5` 仅为示例，应先查看当前 GPU。省略 `--engine` 选择 enabled。此命令保留默认服务，不需要预先执行 start；日志和音频不会在结束时删除。详见 [模型与会话验证](model-validation.md)。

## 可选音乐分析服务

`muscriptor` 与 `moss_music` 是可单独启动的模型服务。独立 Python 客户端分别通过 `EngineManager.music_transcribe()` 和 `EngineManager.music_analyze()` 输入音频文件，返回选段内的估计音符或音乐描述。已有工程 MIDI 仍可读取。

MOSS 包装服务拥有一个本机 SGLang 子进程组，内部端口默认 28007；取消、超时或关闭回收这个完整组，下次请求重新加载。单卡 BF16 配置与用法见 [MOSS](moss-music.md)及[音乐分析说明](music-analysis.md)。不自动驱逐其他服务、寻找空卡或采用其他人的进程。新增两模型最多占两张卡，实际放置须明确配置。
