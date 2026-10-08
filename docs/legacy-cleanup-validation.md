> 历史记录：保留当时测试结果。旧模型 review/pass/fail 判决链已移除；当前观察接口见 [omni-lens](omni-lens.md)，本文不作为当前接口或准确性保证。

> 历史验收记录：描述当时版本，不作为当前安装或使用说明。旧脚本、快照和备份已清理；验收结果保留。

# V1 旧逻辑清理验收

本次删除独立 dsh 命令、源码和工具位置的配置覆盖、第二套密钥加载方式、空 perception 插件及旧 environment.yml。安装和启动共同读取 installation.json；旧字段明确报错，没有兼容转发或系统工具回退。

## 验证结果

| 检查 | 结果 |
| --- | --- |
| 主环境完整测试 | 130 项通过，2 条现有第三方弃用警告 |
| 自定义 runtime / env-root 完整测试 | 130 项通过，同样 2 条警告 |
| 实际自定义目录安装后无参数重复安装 | 沿用原目录，通过 |
| 主环境与自定义安装的 doctor | 各 45 项通过 |
| Shell 语法 / Python 编译 | 通过 |
| 空 HF 缓存下 SAM 分离及 judge | 通过 |
| 空 HF 缓存下 AuK 推理 | 通过 |
| 项目 FFmpeg 独立变速与变调 | 时长及主频验证通过 |
| DeepSeek + Qwen API 完整改字 | 最终通过，使用 1 次自动修正 |

改字指令为将 4 秒输入中的 “Everyday” 替换为 “Everynight”，保持其他语音和背景。第一次编辑被 Qwen 判为未替换目标词，随后系统使用唯一一次修正；第二次编辑评审和最终混音评审均通过。此结果是开发评审器的判断，不是比赛官方评分。

新增测试覆盖旧配置拒绝、缺失安装不猜测路径、环境复用变更需要重新安装、自定义配置选择对应主环境、无参数重装保持位置、失败保留记录、损坏指针恢复、安装归属与来源错误、任务开始前拦截错误源码、禁止系统 FFmpeg 回退。

独立代码审查发现 pnpm 损坏恢复分支缺少 time 导入；已通过失败后通过的回归测试修复。没有遗留的 Critical、Important 或 Minor 审查项。

原有 AuK/SAM Conda 环境未安装或升级依赖，权重未修改。本机 config/local.json 与改造前逐字节一致。实际自定义安装复用已有验证环境，未重建模型环境。

## 本机证据

以下均为本次生成的本机文件，不纳入 Git：

- `.runtime/legacy-cleanup/final-tests.log`
- `.runtime/legacy-cleanup/custom-tests-final.log`
- `.runtime/legacy-cleanup/doctor.json`
- `.runtime/legacy-cleanup/custom-doctor.json`
- `.runtime/legacy-cleanup/custom-install.log`
- `.runtime/legacy-cleanup/offline-smoke/report-all.json`
- `.runtime/legacy-cleanup/live-task/report.json`
- `.runtime/legacy-cleanup/live-task/output.wav`

源码修改前快照和过程记录也保留于 `.runtime/legacy-cleanup`。历史安装记录、旧源码备份及原有任务输出保留，但旧 environment-prefix 和 dsh-runtime.json 不参与当前运行。
