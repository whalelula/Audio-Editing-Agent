# 检查模型服务

在 GPU 机器上完成权重和设备配置后，用 `./run models status` 查看已加载的服务，`./run doctor` 检查当前配置与依赖。要验证真实推理，可指定一个已安装的模型，用短录音执行：

```bash
./run models validate --engine sam --audio example/input.wav \
  --output-dir .runtime/validation/sam-example
```

`--output-dir` 需为新目录或空目录。省略 `--engine` 会验证已启用的模型，`--device cuda:0` 可覆盖选中模型的设备。验证命令启动独立实例，从输入复制最多四秒作短测，结束后保留 `report.json`、模型结果和日志。输出文件及服务检查通过后，声音质量仍需按任务要求试听。
