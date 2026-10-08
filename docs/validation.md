> 历史记录：保留当时输入、接口与测试结果。音乐分析版本已移除旧 review/pass/fail/judge_error 链；本文旧判决及接口不代表当前行为。当前观察接口见 [omni-lens](omni-lens.md)，新验证见 [音乐分析验证](music-perception-validation.md)。

> 历史验收记录：描述当时版本，不作为当前安装或使用说明。旧脚本、快照和备份已清理；验收结果保留。

# V1 验证记录

验证日期：2026-09-21。测试使用当前配置的真实 DeepSeek、Qwen API 和本地 AuK、SAM-Audio 权重。

## 自动检查

- `python -m pytest -q`：76 passed，2 项第三方弃用提醒，无失败。
- `pip check`：通过。
- Python 编译检查及 `./run doctor`：通过。
- 213 个工程、日志和配置文件检查：未发现所配置的 API 密钥。
- 本次使用的 GPU 0、1、2、3、4、7 均已释放；未改变 GPU 5、6 上的原有任务。

## 真实任务

| 任务 | 工具调用 | 模型处理 | 修正次数 | 当前 Qwen 评审 |
| --- | ---: | --- | ---: | --- |
| 全段幅度减半 | 5 | 无 SAM/AuK | 0 | pass |
| Every day → Every night | 8 | AuK + PE 一次 | 0 | 编辑及最终输出 pass |
| 混合音频分离、同样改字、重组 | 9 | SAM + judge 一次、AuK + PE 一次 | 0 | 编辑及最终输出 pass |

使用 4 秒语音；混合用例在其上叠加持续双频背景音。所有输入资产与导入前字节一致，最终输出与工程重新渲染逐点一致。音量任务精确为 0.5 倍。混合任务最终只播放编辑语音和背景两个片段，不叠加原始输入。

以下为当时本机保存记录的位置，不纳入 Git，当前工作目录中未包含这些文件；路径仅用于追溯历史：

- 音量任务：`.runtime/acceptance/gain-final/report.json`
- 改字任务：`.runtime/acceptance/content/report.json`
- 混合任务：`.runtime/acceptance/mixed-final/report.json`
- 结构化验收汇总：`.runtime/acceptance/summary.json`

这些是开发用例的验证，不是 MMAE 全集得分，也不保证任意输入都能通过。

## 调试中发现并修复的问题

- AuK 原始权重存储为 float32 导致 24 GB 显存不足；适配器按配置使用 bf16，VAE 保持原精度。
- SAM judge 包导入包含无关依赖；适配器单独加载官方 judge 模块，不修改上游源码。
- 独立评审发现修正计数、旧结果评审和取消执行的边界问题，均增加回归测试。
- Qwen 最初把波形不一致误判为 AuK 内容编辑失败。现在明确检查听感与语义保持，不要求逐采样点相同，也不建议 V1 不支持的裁剪/拼接。纯音量任务仍用波形证据验证精确倍率。
- 官方 API 的单次网络超时不是完整操作的截止时间。现在独立进程限定每次 Qwen 完整操作默认 600 秒，超时返回错误并停止进程。

修复前的混合用例记录保留在 `.runtime/acceptance/mixed/`：系统只修正一次，仍未通过时记录 fail，没有伪报成功。修复后的同一任务见 mixed-final。

## Conda 迁移验收（2026-09-21）

项目后端和 Qwen 已迁移到 `speech-editing-agent` Conda 环境（Python 3.11.16），67 个固定依赖版本及官方 Qwen 提交保持一致。AuK、SAM-Audio 沿用原环境，dsh 运行目录复用。

- 原有 76 项测试与新增 7 项环境选择测试全部通过，共 83 项；保留两项第三方弃用提醒。
- 未激活环境、实际从 AuK 环境启动、自定义 Conda 搜索路径时，入口均使用项目环境。
- 安装脚本重复执行成功，不删除重建已有环境。
- 真实混合音频任务完成 SAM 分离、AuK 改字、重组，编辑和最终 Qwen 评审均为 pass；未使用业务修正。
- 确认没有进程使用旧环境后，删除项目内的旧 Python 环境目录；历史资产和记录保留。

以下同为当时的本机记录，当前工作目录中未包含这些文件：

- 迁移后的真实任务报告：`.runtime/conda-acceptance/report.json`
- 环境记录：`.runtime/conda-acceptance/environment.json`
- 依赖版本对比：`.runtime/conda-dependency-comparison.json`
