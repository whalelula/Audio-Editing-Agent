# 结构重构验收

日期：2026-10-04。使用已有环境、权重和官方 `@deepseek-ai/dsh@0.2.0-rc.2`；没有安装/升级依赖、下载权重或修改官方 DSH。以下为本次运行结果，不沿用历史推理结果。

维护入口为 `./run models validate`，模型选择、验证路径和安装说明来自同一注册表。代码与使用方式见 [结构与 Python API](architecture.md)、[模型与会话验证](model-validation.md)。

## 自动验证

| 检查 | 源码版本 | 结果 |
| --- | --- | --- |
| Python 完整测试，修复前 | `b61d1bc` | 794 passed、1 skipped、2 warnings；355.15 秒 |
| worker 导入修复相关测试 | `4d33450` 的相同源码 | 139 passed；18.33 秒 |
| Python 最终完整测试 | `4d33450` | **795 passed、1 skipped、2 warnings**；362.19 秒，退出 0 |
| TypeScript typecheck/build | `b61d1bc`；后续 TS 源码未变 | 均退出 0 |

跳过项为主环境缺少 Torch 时的 SAM 张量测试模块；实际 SAM 权重推理另行通过。两项警告来自既有 Starlette/httpx、AnyIO 弃用提示。

完整测试包含已安装的真实官方 DSH、实际 Python HTTP/音频保存与 DSP；Messages 由本地服务确定性回复。覆盖多轮、A→B→A、原生 fork、删除与恢复独立分支、取消等待、过期身份拒绝，以及候选保留和完成/回滚。直接 Python 音频、工具和模型客户端也验证了不启动 DSH。该部分没有调用云端主 Agent。

## 本次四模型真实推理

输入复制自现存语音 fixture，实际 82,560 帧、24 kHz、单声道、3.44 秒。验证使用空闲 GPU 5、随机私有端口和新服务目录，模型顺序运行。

| 模型 | 输出 | 实际调用 | 总耗时 |
| --- | --- | --- | --- |
| SAM | target/residual 各 165,120 帧，48 kHz，单声道，3.44 秒 | 时间定位 + 8 候选分离和评分；全部候选保留 | 124.88 秒 |
| AuK | 87,360 帧，24 kHz，单声道，3.64 秒 | 真实 Qwen 转录 + DeepSeek PE + 情绪编辑 | 31.77 秒 |
| Stable Audio | 176,400 帧，44.1 kHz，双声道，4 秒 | 真实 PE + 雨声生成 | 25.07 秒 |
| ACE-Step | 480,000 帧，48 kHz，双声道，10 秒 | 真实 PE + 无演唱钢琴生成 | 39.45 秒 |

全部输出可解码、非空、有限值且为 FLOAT WAV。每个模型初次加载次数为 1，借用同一模型进程；借用者退出保留服务，所有者退出停止服务。耗时包含各自启动、调用和清理，仅为本次记录，不是性能比较。声音质量和编辑效果没有作为听感评分宣称通过。

首轮 `--engine all` 在 `b61d1bc` 上运行：SAM、Stable、ACE 通过；AuK 启动失败。根因是以脚本启动 worker 时，`models/auk` 遮蔽了外部源码中的 `auk.infer`。新增真实生产启动回归先复现失败，再修复 worker 的脚本导入路径；无关工作目录与继承的 `PYTHONPATH` 均有覆盖。`4d33450` 只重跑 AuK，成功；其余三模型未重复重推理。最终完整测试在修复后的源码上重新运行，首轮失败证据保留。

源码 commit 均核对安装锁；ACE 权重的 base/common revision 有本地下载记录支持。Stable 权重缺少可核实的本地版本记录，仍保持未知，没有用锁文件冒充实际权重版本。

## 证据与清理

本机证据目录（不纳入 Git）：`.runtime/validation/structure-20261004T071543Z/`。

- `full-pytest-final.log`：最终完整 Python 测试；`full-pytest.log` 保留修复前完整结果。
- `typecheck.log`、`build.log`：TypeScript 结果；退出码记录于 `before.json` / `summary.json`。
- `models/report.json`、`models.log`：首轮四模型实际验证，包含 AuK 失败。
- `auk-import-red.log`、`worker-fix-focused.log`：问题复现与相关回归。
- `auk-retry/report.json`、`auk-retry.log`：修复后 AuK 实际成功结果。
- 每个模型目录保留 WAV、JSON、服务配置和日志；`summary.json` 汇总版本、结果与服务状态。
- `before.json`、`retry-before.json`、`after-models.json`：GPU 与原有进程身份记录；所有自有服务记录复查均已停止。

原有 GPU 进程 `1489695`、`2888105`、`3175209`、`3292089`、`3738885` 的身份保持不变；GPU 5 最终恢复到 3 MiB。没有停止或替换外部服务。

统一入口与正式会话测试覆盖旧角色后，删除了 `scripts/smoke_engines.py`，以及明确批准的五个临时脚本：`live_chat.py`、`live_chat_resume.py`、`live_models.py`、`live_sam_retry.py`、`live_stable_retry.py`。历史日志、JSON 和 WAV 保留；删除时核对的 10,702 个证据文件大小与修改时间均未改变，详见 `cleanup.json`。旧验收文档仍保留其原日期、范围与限制。
