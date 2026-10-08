# 主分支与音乐实验分支

`all_modality` 是公共代码开发分支；`feat/music-perception-infra` 用于验证新的观察和 skills。公共修复先在主分支验证，再同步实验分支。实验评审流程只有在用户确认效果后才合入主分支。

| 范围 | all_modality | feat/music-perception-infra |
| --- | --- | --- |
| 默认模型和工具 | 保留原配置，新音乐能力默认关闭 | 原有四模型加 MuScriptor、MOSS，开放完整编辑、生成、分离和分析 |
| skills | 保留原有集合 | 使用新版集合 |
| Qwen 比较 | `omni_review`，结构化评审 | `omni_compare`，同题独立观察 |
| 完成报告 | 当前导出的最近 `review` | 显式 `evidence_ids` 与证据摘要 |
| 项目格式 | version 6，无旧项目迁移 | 相同 |

共享范围包括：音频/MIDI 存储、音乐及 DSP 分析、模型接入与进程管理、历史观察查询、上下文摘要、安装检查、原生工具传输。配置、skills、评审接口及其测试和说明是有意保留的差异，不以整目录覆盖方式同步。

## 暂缓合入的评审边界

- `speech_agent/perception/` 中的 Qwen、进程/传输及 OmniLens 评审实现；`music_lens.py`、`features.py`、音频范围处理仍共享。
- `execution/registry.py` 与 `tools.py` 的 review/compare 及 finish 入口，`completion.py` 的报告组装，`context.py` 的 reviews 字段和写入。`available_observations()`、时间排序与 MIDI 方法仍共享。
- 安装检查中 Qwen 工具需求的名称、omni-lens/workflow/playing 提示词，以及相应旧评审/新观察测试。公共音乐测试保存在 `test_music_tools.py`，分支完成报告测试单独保存。
- 分支默认配置、profiles、skills，以及说明上述差异的文档段落。

修改上述交叉文件时按功能合并：既不能丢掉历史观察和音乐接口，也不能在主分支删除旧评审。新增差异必须有明确理由、测试及用户认可的范围；不能把无关修复留在实验分支。

## 同步方法

1. 保证两边工作区改动已经保存，记录合并前提交。公共修改在 `all_modality` 完成并通过相关测试。
2. 在实验分支正常合并主分支。逐项检查上面的差异边界，保留实验行为并接收公共修复；不通过整文件取一侧来处理交叉逻辑。
3. 两边分别检查工具名单、skills、完成报告及公共音乐行为。涉及公共执行逻辑时运行完整测试和原生构建检查。
4. 只有用户确认实验效果后，才统一合入新评审、报告、配置、skills 和对应测试。

## 本机运行

`.runtime`、`config/local.json` 和凭据不随 Git 同步。保留各工作树自己的安装记录、插件构建和服务目录；只复用已有依赖路径，不链接整个 `.runtime`。

两种配置切换运行。实验服务使用自己的记录目录和端口 18102–18107；模型设备为 SAM 0/评分1、ACE-Step 2、MuScriptor 3、MOSS 4、Stable Audio 6、AuK 7。Qwen 沿用现有远端连接。本机参数只写入忽略提交的配置。

启动前确认设备空闲及待切换服务已释放资源。不得停止其他用户任务，也不自动驱逐主分支服务。本次集成仅做配置与模拟启动验证，未验证六模型同时加载的容量。

正式文档只维护当前方法与约束；临时计划、容量报告和验收日志放在 `.runtime`。
