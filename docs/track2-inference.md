# Track 2 整批推理

`scripts/run_track2_inference.py` 读取官方 `Track2-Agent/track2_agent.json`，使用一个 `SessionCoordinator` 和官方 DSH 进程并行执行不同 ID。每个 ID 有独立 root session 和音频工程；同一 ID 的多轮指令按顺序复用该工程。不会重试任务、提高预算或自动采用未提交候选。

## 配置与运行

依据 [配置样本](../config/track2-inference.example.json) 在现有 runtime 下创建本次配置，填写本地数据目录、runtime、输出父目录、最终保存父目录和已验证的云服务 manifest。`parallelism` 是同时执行的 ID 数，`expected_count` 用于完整性校验。部署 manifest 经现有 MMAE 入口的 `verified_client()` 校验；客户端与安装路径沿用现有项目配置合并方式。凭据只由原程序按文件路径加载，不写入本次配置。

使用现有安装记录中的 `main_python`：

```bash
"$MAIN_PYTHON" -B scripts/run_track2_inference.py --config "$BATCH_CONFIG" --prepare-only
"$MAIN_PYTHON" -u -B scripts/run_track2_inference.py --config "$BATCH_CONFIG"
```

`--prepare-only` 校验全部数据引用、部署证据和安装记录，保存准备记录但不启动推理，也不复制到最终目录。正式执行应放在 tmux 中，保持 `-u` 以即时显示进度；本次启动脚本和日志放在本次 runtime 目录。程序输出：

```text
[0/500] START parallelism=5
[1/500] <id> elapsed=120.3s status=completed
[2/500] <id> elapsed=183.4s status=incomplete
```

每条耗时包含该 ID 的工程创建、全部执行轮次和格式转换。共享服务依其现有容量排队；`parallelism=5` 不代表所有音频模型均有五个工作槽。没有修改模型候选数、精度或环境。

## 输入与逐轮保存

每轮保留原始文字，并附上音频在该轮中的顺序、原始相对路径和工程素材 ID。第一份音频仅导入素材库并记录为 `original_sample_id`，第二份及其余附件通过 `Project.import_asset()` 作为有序输入素材导入，各素材的角色由原始指令指定；三份音频不会丢失。新建 session 从空 Playlist 开始，由 Agent 在 `run_python` 中调用 `project.add_clip()` 显式加入输出片段，首次加入的素材确定输出格式。后续轮次继承已接受的编排，重复提及原始文件时仍使用同一素材，不把播放状态重置为输入文件。原始消息、素材映射、原生 root ID、逐轮报告和事件保存在本次结果与 session 目录中。

一轮只有 `completed` 且 `committed=true` 才继续下一轮。`incomplete`、`uncertain`、`agent_error`、`cancelled` 等保留真实状态并停止该 ID 后续轮次。最后一轮没有工程当前采用的导出，或导出不符合时长要求时记为 `export_failed`。不从原始输入或未采用的候选补齐缺失输出。

## 输出与完成后复制

运行名自动取 UTC 时间、真实 Git 分支（detached 时使用 HEAD）和 worktree 目录名；完整 Git 路径、HEAD 和 dirty 状态另行保存。每次创建新目录，已有结果不会被覆盖：

```text
<output_root>/<UTC>_<branch>_<worktree>/
  sessions/                       原生历史、独立工程、模型候选和 profile
  results/
    audio/<id>.wav                最终采用的音频，16kHz、mono、PCM_16
    traces/<id>.json              原始消息、素材映射、逐轮报告、耗时与状态
    traces/<id>.events.jsonl       该 root 的事件
    submission.jsonl              每行只有 id、audio_path
    run_meta.json                 计数、缺失ID、有效性与复制状态
    progress.json                 已结束数量与状态计数
    launch.json、git-identity.json、batch-config.json
    client-config.sanitized.json、deployment-manifest.sanitized.json
    service-readiness.json
```

所有 ID 结束后，整个 `results/` 一次性复制到 `<archive_root>/<同一运行名>/`。工程、模型候选和完整原生历史仍保留在 runtime 的 `sessions/`，其路径在报告中可追溯；不会复制整个 runtime、模型或环境。复制时先保存 `copy_status=ready`，成功后两处更新为 `completed`；复制出错会报错退出，已有归档不覆盖。

官方有效结果要求全部 500 ID 各一份 16kHz mono 16-bit PCM WAV，时长大于 0 且不超过 300 秒，`submission.jsonl` 的 `audio_path` 为 `audio/<id>.wav`。程序使用已安装 ffmpeg 仅转换最终已采用音频的格式，不截短音频。`submission_valid` 的大小检查仅统计提交音频和 manifest，总和须不超过 2 GiB；不包含 tar 头与填充，不能代替完整提交包的大小检查。完整审计材料另随结果保存；本入口不生成或上传参赛压缩包。

有失败时仍在全部任务结束后复制整批结果，但 manifest 只列真实成功导出的 ID，`submission_valid=false`、`missing_ids` 列明缺失，程序退出码为 2。这种目录是带失败证据的批次记录，不能作为完整官方提交。全部通过且复制成功才退出 0。离线测试、服务就绪、任务完成和音频效果是不同结论；本入口不声明主观效果通过。

在数据版本未记录时，`launch.json` 将其记为 `unrecorded`，不会把当前远端 revision 当作本地版本。数据格式与提交要求依据 [官方 Track 2](https://audio-editing-challenge.github.io/track2/) 和 [提交指南](https://audio-editing-challenge.github.io/submission/)。会话保存和未完成规则见 [会话说明](sessions.md)。
