# 空运行目录部署验收

日期：2026-10-04。分支为 `refactor/audio-agent-structure`，被验证的程序源码为 `4ebc142`。本次从空 `.runtime` 部署四模型，复用已有 Conda 环境和权重；没有修改部署脚本或其他程序源码。

首次安装与相同命令的重复执行均成功。当前 `.runtime` 的安装记录属于 `audio-agent-structure` 工作树，不指向已移除的旧工作树。

## 实际执行

工作目录：`/mnt/workspace/jingchong/code/_speech_editing_agent/.worktrees/audio-agent-structure`。

先将本次较早生成的运行目录保留为 `.runtime.reuse-backup-20261004T082342Z`。确认目标 `.runtime` 不存在后，在 tmux 中执行以下命令；没有向新目录预先复制源码、工具、插件或安装记录。正常下载缓存保留。

```bash
CONDA_EXE=/mnt/workspace/jingchong/miniconda3/bin/conda \
./scripts/setup_env.sh \
  --runtime "$PWD/.runtime" \
  --env-root /mnt/workspace/jingchong/miniconda3/envs \
  --models sam auk stable_audio ace_step \
  --ace-base-dir /mnt/workspace/jingchong/code/_speech_editing_agent/v1/.runtime/downloads/ace_step-base-e432212fec32b8965a14ffa57ae653438d6abd14 \
  --ace-common-dir /mnt/nas/share/checkpoints/ACE-Step-1.5
```

四模型源码由脚本按锁定 commit 获取。FFmpeg 下载文件为 41,888,096 字节；官方 DSH 使用 `0.2.0-rc.2` 发布包，npm 记录安装了 541 个包。环境和权重位置来自本机配置，没有复制或重建 Conda 环境，没有下载模型权重。ACE 的私有目录由脚本生成，大型权重仍链接到已有位置。

上述绝对路径是本次服务器上的实际参数。迁移到其他位置时，需要提供目标机器的环境和权重路径，不能照搬这些路径或旧安装记录。

## 检查结果

| 检查 | 结果 |
| --- | --- |
| 从空目录安装 | 退出 0，164.16 秒 |
| 完全相同命令再次执行 | 退出 0，9.09 秒 |
| 四模型资产、源码、环境依赖和导入 | 57 项通过 |
| 官方 DSH | 发布包、编译入口及本地扩展检查通过 |
| 项目插件 | 9 个入口生成完整，TypeScript 检查退出 0 |
| 新 FFmpeg 实际处理 | 2 秒输入，播放速度 1.25、升调 2 个半音；导出 38,400 帧、24 kHz、单声道 FLOAT WAV，数据有限且非空 |
| DSH、会话及直接 Python 音频测试 | 19 passed、2 个既有依赖弃用警告；52.10 秒 |
| `./run doctor` | 54 项通过，2 项服务未启动；退出 2，`ready=false` |

相关测试命令：

```bash
/mnt/workspace/jingchong/miniconda3/envs/speech-editing-agent/bin/python -m pytest \
  tests/test_dsh_runtime.py tests/test_native_sessions.py tests/test_audio_api.py -q \
  --basetemp .runtime.reuse-backup-20261004T082342Z/provisioning/empty-deployment/pytest
```

测试包含真实官方 DSH 的工具调用、会话保存，以及音频会话分叉、删除父会话后恢复子会话；模型回复由本地测试服务确定性提供。音频变速、变调验证使用新安装记录中的 FFmpeg。检查脚本及其结果保存在下述证据目录。

`doctor` 的两项未通过项仅为 `sam.service`、`auk.service`：本次没有启动模型服务，因此不宣称整体 `ready=true`。依赖、资产、凭据存在性及 Qwen 连接等其余检查通过；默认配置仍只启用 SAM、AuK，四模型均已安装。四模型的完整生成实测和整个 Python 测试集不属于本次执行范围。

## 重复执行与资源保留

- 两次命令参数完全相同，安装记录内容及四模型源码 commit 相同。
- 抽查的 532 个已安装文件（下载文件、FFmpeg、源码 HEAD、npm 包元数据及入口等）的 inode、大小和修改时间保持一致；重复执行日志没有再次安装 npm 包。项目插件按脚本正常重新构建，不将生成文件的时间戳变化视为重新安装依赖。
- 1,591 个既有环境元数据文件未变化，也没有新增对应元数据文件。
- 11 个共享权重文件或目录的元数据未变化；这是路径和元数据检查，不是逐字节校验。
- 安装前记录的 3 个已有 GPU 进程身份保持不变。本次没有启动、停止或加载模型服务。
- 本机配置、运行目录和备份不纳入 Git。备份是历史结果和证据的保留目录，不是重新配置过的可运行副本。

## 本机证据

证据目录：`.runtime.reuse-backup-20261004T082342Z/provisioning/empty-deployment/`。

- `install.log` / `install-result.json`：首次空目录安装及退出码。
- `repeat.log` / `repeat-result.json`：重复执行及退出码。
- `before.json` / `before-repeat.json` / `summary.json`：初始状态、复用检查与最终汇总。
- `installation-checks.json` / `verify-deployment.py` / `verify.log`：四模型检查及验证代码。
- `typecheck.log` / `typecheck-result.json`、`pytest.log` / `verification-exits.json`：插件及相关测试结果。
- `dsp-result.json`、`dsp-input.wav`、`dsp-project/`：实际音频输入、工程及输出。
- `doctor.json` / `doctor.stderr`：完整检查结果，保留服务未启动的实际状态。

原复用部署的日志仍保留在备份目录的 `provisioning/` 下，与本次空目录结果分开。
