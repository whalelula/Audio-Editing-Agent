# 共享运行验证

验证日期：2026-10-04。完成标准：同一次 chat 共用官方 DSH 进程和工具后端，切换工程时保持音频与历史隔离；run/chat 输入或执行前准备启用模型，复用原有服务，退出只回收本次新启动的服务；AudioClip 在创建和替换时验证，保持音频对象身份和工程保存格式。

## 官方 DSH 与实际音频处理

`tests/test_shared_harness.py` 使用已安装的官方 `@deepseek-ai/dsh@0.2.0-rc.2`、实际 Python HTTP 后端、工程保存和 DSP（播放音频处理）。Messages API 由本地 HTTP 测试程序返回确定的工具调用；不调用真实云端 LLM，音频模型和感知接口使用替身。

检查覆盖 A→B→A、多轮恢复、官方分叉、删除后继续使用独立分支、同一进程/工具目录/配置复用、延迟请求隔离，以及原生请求取消后等待 Python 中已开始的工具结束。单次 run 检查实际修改音量、导出 WAV 和显式完成，输出为输入幅度的两倍。共享会话中的播放修改和每轮基准渲染使用实际工程与 DSP。

本机记录：`.runtime/validation/shared-harness-isolation.log`、`shared-harness-single-run.log`、`shared-harness-admission-final.log`、`shared-harness-full-final.log`。这些检查证明控制与音频路径有效，不证明云端模型自主决策或音频模型推理质量。

## 四个模型实际加载

使用 GPU 5、独立服务记录目录和端口，实际读取已有权重。四个模型均在所有者启动时就绪；第二个调用者复用同一服务，退出后保留服务；所有者退出后服务停止。

| 模型 | 加载与生命周期验证 | 脚本记录耗时 |
| --- | --- | --- |
| SAM | 首次加载次数 1；终止模型进程后，同一服务重新加载，次数变为 2 | 125.39 秒 |
| AuK | 加载次数 1，复用期间不重复加载 | 26.56 秒 |
| Stable Audio | 加载次数 1，复用期间不重复加载 | 25.32 秒 |
| ACE-Step | 加载次数 1，复用期间不重复加载 | 76.23 秒 |

证据：`.runtime/validation/shared-model-lifecycle-20261004/results.json`，日志为 `.runtime/validation/shared-model-lifecycle.log`。耗时包含脚本中的加载、复用和退出检查，不能作为单次推理性能比较。既有 V1 SAM、ACE-Step 服务未改变。

清理错误修复后，另以实际 AuK 权重运行 `run_chat`，通过官方 DSH 和实际 DSP 完成 A→B→A：首次输入前模型已就绪；两个会话、三轮任务、一个配置目录；七次观察中模型服务及模型进程编号相同，加载次数始终为 1；最终 A 音量为 4、B 为 3。AuK 工具被隐藏时仍按 enabled 配置加载，退出后本次新启动的服务停止。

证据：`.runtime/validation/shared-chat-model-final-20261004/result.json`，日志为 `.runtime/validation/shared-chat-model-final.log`。该检查也使用本地确定的 Messages 回复。

上述两组实际模型检查验证权重加载、复用、恢复与回收，**没有新增音频模型推理，也没有真实云端 LLM 调用**。此前实际模型推理及 DeepSeek 调用见 [历史 DSH RC2 验证记录](dsh-rc2-validation.md)，其日期、代码版本和结果单独保留。

## 自动检查的边界

`tests/test_model_bootstrap.py`、`tests/test_model_commands.py`、`tests/test_model_services.py` 中的轻量测试服务不读取真实权重，用于检查启动并发、身份核对、取消、超时和失败清理；终端输入替身检查加载先于输入。它们不替代上述实际模型检查。

`tests/test_audio_clip.py` 检查严格数值与范围、不可变性、位置参数、替换重验证、AudioSample/数组身份，以及只含资产 ID 和标量的工程保存与重新读取。`tests/test_project.py` 另检查实际渲染、音量、独立速度/音高和资产保持。

完整 Python 检查使用既有 `speech-editing-agent` 环境，最终冻结源码检查为 **738 通过、1 跳过、2 个既有弃用警告**，耗时 350.60 秒，退出码为 0。主环境缺少 Torch，跳过 SAM 张量测试模块；Starlette/AnyIO 弃用警告与本次修改无关。最终综合测试记录为 `.runtime/validation/shared-harness-task3-full.log`。本次没有更改依赖、系统环境或官方 DSH 源码。
