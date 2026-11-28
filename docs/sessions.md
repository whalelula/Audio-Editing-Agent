# 交互会话

运行 `./run chat`，也可用 `./run --config config/profiles/waveform.json chat` 只执行波形操作。在终端中输入：

```text
/new --audio example/input.wav
将整段录音的幅度减半，并导出结果。
```

| 命令 | 作用 |
| --- | --- |
| `/sessions` | 查看会话 ID 和最近状态 |
| `/resume ID` | 继续已有对话与工程 |
| `/fork` | 从已结束的一轮创建独立副本 |
| `/exit` | 退出 |

每轮复用该会话已采用的播放列表。处理中按 `Ctrl+C` 可取消本轮并恢复先前的播放状态。会话默认保存到启动目录的 `.speech-agent/sessions/`，使用 `./run chat --sessions-dir /path/to/sessions` 可更改位置。
