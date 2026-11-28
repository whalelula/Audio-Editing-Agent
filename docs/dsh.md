# DSH 角色与配置

router 维护根工程与播放列表，可以用 `run_python` 处理波形或委派编辑。worker 在独立工程内调用工具并交回候选。只有 router 决定最终采用哪些素材。`workflow_finish` 完成本轮，`workflow_stop` 停止本轮。

| 配置 | 用途 |
| --- | --- |
| `dsh.base_url`、`dsh.model` | router 与 worker 的 DeepSeek 接口和模型名。默认使用 Messages 接口。 |
| `dsh.api_key_env` | 存放密钥的环境变量名，默认为 `DEEPSEEK_API_KEY`。 |
| `deepseek.base_url`、`deepseek.model` | 模型提示词增强使用的接口与模型名。 |
| `loop.router_tools`、`loop.worker_tools` | 各角色可用工具，同时受插件开关和已启用模型限制。 |

默认值见 [default.json](../config/default.json)。本机设置放在 `config/local.json`，特定任务可用 `./run --config /path/to/task-config.json …` 覆盖。配置改动在下次启动时生效。
