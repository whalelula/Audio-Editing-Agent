# 音频模型服务

## 同机 GPU

在 `config/local.json` 设置 `model_services.mode` 为 `local`，将所需模型名填入 `model_services.enabled`，为每个模型指定权重和设备。以下命令管理已选服务；加 `--engine sam` 可只操作 SAM。

```bash
./run models start
./run models status
./run doctor
./run models stop
```

`run` 和 `chat` 会自动准备启用的本地模型，退出时回收本次新启动的服务。用 `models start` 预先加载的模型可跨任务复用。

## 自备远端 GPU

自行部署模型服务，通过 SSH 将模型端口转发到本机。客户端使用 [remote.example.json](../config/remote.example.json)，将 `enabled` 和 `connection_file` 改为自己的模型列表和连接清单。运行 `./run --config /path/to/client.json models status` 检查连接。
