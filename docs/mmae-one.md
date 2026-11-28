# MMAE 单条任务

`scripts/run_mmae_one.py` 按配置中的 `sample_id` 选择一条 MMAE 记录，通过已有 `./run` 启动开发机上的 Agent。输入必须是一轮 user 消息、一个文本项和一个本地音频项。未知或重复 ID、多轮、多音频及其他内容类型均报错，不会只取第一项。

本入口保留完整音频和原始指令，不传入 rubric，不执行官方整套 MMAE 评分。它不启动云服务、不创建隧道，也不直接调用 AuK。

## 配置与准备检查

配置示例为 [mmae-single.example.json](../config/mmae-single.example.json)。配置必须包含下面六项；路径可写绝对路径，或相对于该配置文件的路径，支持环境变量和 `~`。

| 字段 | 用途 |
| --- | --- |
| `sample_id` | 唯一 MMAE ID，不使用数组位置 |
| `metadata` | MMAE-meta.json |
| `audio_root` | 本地数据根目录；不从工作目录或代码目录尝试备用路径 |
| `deployment_manifest` | 部署生成的 deployment-manifest.json |
| `output_root` | 保存每次独立运行目录的根目录 |
| `expected_cloud_engine` | 需要在工程中观察到的编辑模型，如 `auk`；不会替 Agent 选工具 |

从项目根目录解析安装记录中的主环境。将 `MMAE_CONFIG` 设为自己填写的单条配置文件：

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
"$speech_env_prefix/bin/python" scripts/run_mmae_one.py --config "$MMAE_CONFIG" --prepare-only
```

`--prepare-only` 解码完整输入、保存原始样例和解析结果，不读取服务健康状态、不启动 Agent。云端尚未部署时也可运行。返回 `prepared` 只说明本地输入准备完成。

每次自动创建 `output_root/mmae-one-<UTC时间>-<sample_id>/`。可通过 `--output-dir` 指定 `output_root` 下的新目录；目录已存在时即拒绝，包括空目录。失败后使用新目录重试，保留原记录。

## 正式提交

部署的唯一 manifest 入口为配置中的路径，客户端配置来自其 `client_config_path` 字段。入口复用部署生成的 [manifest 校验器](../deployment/services/manifest.py) 及 [schema](../deployment/services/manifest_schema.json)，要求 `schema_version=1`、`protocol_version="audio-artifacts/1"` 和 `status=services_verified`；所有必要检查必须标为 `kind=real` 且通过。校验器同时读取验证证据文件、核对部署身份和 SSH 节点覆盖。没有 manifest、契约不满足或配置路径无效时，入口保存 `blocked` 报告并退出，不调用 Agent。模拟验证不能满足这一条件。

客户端必须明确选择远端模型和远端 Qwen；Qwen/DSH 地址须与 manifest 中的 SSH 转发地址一致。编辑模型连接文件必须是 manifest 指定的同一文件，其协议、部署、服务实例和代码版本也必须一致。入口不读取 token 文件来做这些检查。

服务端部署和客户端清单匹配后运行：

```bash
"$speech_env_prefix/bin/python" scripts/run_mmae_one.py --config "$MMAE_CONFIG"
```

实际调用保存为参数数组：

```text
./run --config <manifest中的客户端配置> run --audio <完整输入> --instruction <原文> --output-dir <新目录>/project
```

Agent 在开发机运行，模型连接、身份验证、上传下载、请求恢复和生命周期均由部署的现有实现处理。断线或失败不会由本启动器自动重试生成。

## 状态与证据

| 状态 | 已确认内容 |
| --- | --- |
| `prepared` | 选中唯一支持的记录，完整输入可解码；Agent 未执行 |
| `blocked` | 部署前置条件不满足；Agent 未执行 |
| `failed` | 输入、CLI 完成状态、音频或本地工程检查失败；保留失败证据 |
| `agent_completed` | CLI 退出码 0、Agent 明确 completed、有效输出和本地工程检查通过；仍需真实云端、质量和复用验收 |

退出码 `0` 对应 `prepared` 或 `agent_completed`，其余为 `2`。`validation_status` 仍为 `pending`，不得把入口退出码 0 当作整个阶段验收通过。

启动器检查本地工程所有资产及登记信息、播放格式与长度限制、原始输入字节完整性、必要日志和模型操作记录。候选导出必须存在，最终导出必须对应当前播放状态。只有所需模型输出进入最终播放来源关系才认可编辑操作。纯 DSP 或仅导出不算 AuK 编辑。AuK 操作名称本身不证明请求来自该部署实例。

远端证据直接读取传输协议已保存的 `request.json`、`complete.json` 与 `artifacts/.transfer-result.json`，不另建协议。入口核对请求、实例、部署和代码身份，检查所有列出的本地产物；原样下载的文件核对大小，路径被重写的 JSON 核对可解析性。收据和 PE 元数据可标为 `recorded`，表示证据已收集，仍不代替实时服务检查或最终质量验收。

输入、模型资产和最终导出分别记录实测采样率、声道、帧数、时长和峰值。AuK 模型资产可以是 24 kHz 单声道，而最终工程按输入保持 48 kHz 双声道；不会强制把最终导出判为 24 kHz 单声道。

每次运行保留：

- `run-config.json`、`sample.json`、`selection.json`：任务配置、完整原始记录和输入来源。
- `command.json`、客户端与 manifest 的脱敏副本：实际参数及配置来源。
- `agent.stdout.log`、`agent.stderr.log`：CLI 输出与失败记录。
- `project/`：原有 Agent 工程、资产、候选、操作记录、turn context、DSH 日志及运行环境记录。
- `mmae-validation-report.json`：完成状态、音频实测、模型操作、转录与评审记录，以及失败和未验证项。
- `predictions.json`：仅在本地完成检查通过时产生，包含一条 ID、原 messages 和指向本地输出的 assistant 音频项。它不是评分报告。

评审原始 `pass`、`fail`、`uncertain`、`judge_error` 按原值记录；Agent completed 不会改变评审结论。另行检查评审是否覆盖原题中的编辑与保留要求。无评审或评审错误不得记为质量通过。

## 自动测试

```bash
"$speech_env_prefix/bin/python" -m pytest -q tests/test_mmae_one.py
```

这些测试运行真实数据解析、文件检查与本地 Project，但使用 subprocess 测试替身代替 Agent 和云端推理。它们验证 ID 选择、路径、指令保真、单条范围、失败证据和完成状态判定，不能证明云端部署或编辑质量。
