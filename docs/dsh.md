# dsh 音频专用运行方式

本项目从官方仓库获取固定 commit，仅启用 agent loop、DeepSeek、完整会话日志和音频工具。没有 Shell、任意文件编辑、子代理或人工问答工具。

## 安装与运行

在 `v1/` 中使用统一入口：

```bash
./scripts/setup_env.sh
./run doctor
./run run --audio /path/input.wav --instruction '将音量减半' --output-dir runs/example
```

独立 dsh 安装与启动命令已删除。安装源码和工具位置来自当前安装记录；`--runtime` 支持自定义目录。Node 固定 24.19.0，pnpm 固定 11.7.0。Linux x64 使用与源码匹配的官方 native addon，不下载 Electron 或浏览器。

模型名使用 `deepseek.model`。`dsh` 仅提供 `runtime_dir`、`timeout_seconds`、`tool_timeout_seconds` 设置；默认单工具 2500 秒，总任务 7200 秒。源码与 Node 不能通过用户配置覆盖。`SPEECH_AGENT_NODE` 已移除。

内部 `run_dsh` 函数只接受统一配置加载器解析后的安装信息，不是独立用户入口。完整会话记录位于输出工程的 `.dsh/sessions/`，不能用 stdout 事件代替。凭据从环境传入，不写入 profile 或 skill。

用户入口先完成 Qwen 初始音频分析及结构检查，再调用 `run_dsh`；DeepSeek 首次请求已包含原始音频画像和用户指令。分析失败不会启动 dsh。这个前置顺序由 Python 启动流程保证，不依赖 LLM 自行安排两个工具的先后。

## 插件与权限

三个插件为 editing、planning、mixing。editing 同时注册 sam-separation-tool 和 AuK-tool，内部模型进程独立。每个插件只注册后端工具目录中自己所属的工具；后端检查参数并执行。感知和评审工具属于 planning，底层复用官方 Qwen API 插件，不额外加载空插件。

工具通过仅监听本机的 Python 服务调用，携带本次运行的授权 token。模型只能使用已有项目资产 ID，不能访问任意文件。并行工具调用数固定为 1，以保持工程操作顺序。

`maxParallelToolCalls=1` 限制执行并发，不限制模型一次提出多个调用。`perception_describe` 现在只读初始缓存，不再次调用 Qwen。`workflow_stop(reason)` 属于 mixing 插件，用于任务关键信息不足时以 `uncertain` 结束；停止后禁止进一步修改或导出，收尾保留停止报告且不生成 `output.wav`。

## 验证

测试使用真实 dsh 和本地模拟 API，检查工具注册、调用和完整会话保存，不消耗云 API 配额。先安装，在 `v1/` 执行：

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pytest -q tests/test_dsh_launch.py tests/test_dsh_runtime.py
```

测试读取所选安装记录，自定义 runtime 与默认目录采用相同验证。缺安装会报错，不静默跳过。
