> 历史记录：保留当时测试结果。旧模型 review/pass/fail 判决链已移除；当前观察接口见 [omni-lens](omni-lens.md)，本文不作为当前接口或准确性保证。

> 历史验收记录：描述当时版本，不作为当前安装或使用说明。旧脚本、快照和备份已清理；验收结果保留。

> 此为此前的安装迁移验收；后续清理及最新测试结果见 [旧逻辑清理验收](legacy-cleanup-validation.md)。

# 安装与迁移验收

本次同时验证两种安装方式：本机复用已有 AuK、SAM Conda 环境，以及独立项目副本从公开来源创建全部新环境。后者复用用户提供的权重文件，没有复用原模型 Python 环境或原模型源码目录。

| 检查 | 复用环境 | 全新环境 |
| --- | --- | --- |
| 固定版本安装及重复安装 | 通过 | 通过 |
| `doctor` | 45 项通过 | 45 项通过 |
| 完整 Python 测试 | 105 项通过 | 105 项通过 |
| 空 HF 缓存、离线 SAM 分离及 judge | 通过 | 通过 |
| 空 HF 缓存、离线 AuK 编辑 | 通过 | 通过 |
| DeepSeek + Qwen API 完整改字任务 | 通过，0 次修正 | 通过，0 次修正 |

完整任务将 4 秒输入中的 “Everyday” 改为 “Everynight”，由当前 Qwen 评审器判定通过；这不代表比赛官方评分，也不保证所有输入都能保持非目标细节。测试覆盖项目提供的 FFmpeg 独立变速、变调，校验时长及主频。

两个测试环境各有 2 条现有第三方弃用警告，无测试失败。Shell 语法检查和 Python 编译检查通过。原有 AuK、SAM 环境未安装或升级依赖。

## 安装可靠性

审查后补充了中断安装恢复、未完成工具下载恢复、模型文件完整性、安装与运行路径一致性、项目 Node 优先级，以及 Conda 包构建版本检查。对应回归测试已包含在上述 105 项中。

源码版本见 `config/sources.lock.json`；环境版本见 `environments/*.conda.lock` 和 Python 依赖锁定文件。Node 为 24.19.0，DSP FFmpeg 为 7.0.2，SAM 环境共享 FFmpeg 为 7.1.1。

## 本机证据

以下文件是本次验证生成的本机记录，不纳入 Git：

- `.runtime/portability-work/tests-delivery.log`：复用环境完整测试。
- `.runtime/portability-work/doctor-local-final.json`：复用环境检查。
- `.runtime/portability-work/offline-local-smoke/report-all.json`：离线模型测试。
- `.runtime/portability-work/live-local/report.json`：完整任务评审。
- `.runtime/portability-work/clean-install.log`：全新环境安装日志。
- `.runtime/portability-clean/project/.runtime/tests-delivery.log`：全新环境完整测试。
- `.runtime/portability-clean/project/.runtime/doctor-final.json`：全新环境检查。
- `.runtime/portability-clean/project/.runtime/offline-smoke/report-all.json`：全新环境离线模型测试。
- `.runtime/portability-clean/project/.runtime/live-task/report.json`：全新环境完整任务评审。

安装方法和权重要求见 [安装说明](installation.md)。
