# 远端模型服务与打包

Agent、音频工程和最终 WAV 可以留在客户端。远端服务通过 `audio-artifacts/1` 接收请求和文件，客户端按回执取回产物。客户端和服务端可以使用不同的文件路径。

## 连接已有服务

1. 在客户端仓库安装基础环境。模型权重和 GPU 环境由服务端提供。
2. 以 [remote.example.json](../config/remote.example.json) 为起点创建自己的客户端配置。`model_services.connection_file` 指向本次部署生成的连接清单。`model_services.enabled` 只列该部署提供的模型。
3. 通过自己的网络连接让清单中的服务在客户端本地端口可达。每个模型的 `service_url` 须与清单 URL 一致。清单记录协议、部署标识、服务实例和参数，并以 `token_file` 指向客户端的凭据文件。密钥和实际连接清单应保存在私有目录。
4. 用同一份客户端配置检查并运行。`doctor` 也会检查需要的 Qwen 端点。听评、转录和编辑各有独立服务，见[听评配置](qwen.md)。

```bash
./scripts/setup_env.sh --base-only
./run --config /path/to/client.json models status
./run --config /path/to/client.json doctor
./run --config /path/to/client.json run --audio input.wav \
  --instruction '提取录音中的讲话声' --output-dir runs/isolated-speech
```

远端模式中 run/chat 借用已加载的服务。退出 Agent 只结束客户端。需要跨任务持有的模型进程在部署端管理。

## 生成模型服务代码包

以 [cloud.example.json](../config/cloud.example.json) 复制出自己的部署配置，填写部署 ID、持久存储和权重挂载路径、GPU 分配以及服务设置。`project_settings` 中的权重路径须与挂载内容对应；SAM 的离线 tokenizer 缓存也须可读。只填写凭据文件的位置。打包器会将传入的部署配置写入服务包。

在仓库根目录运行，目标目录应尚不存在：

```bash
python3 deployment/package_services.py --source . \
  --destination ../editing-agent-v2.0-services \
  --cloud-config /path/to/deployment.json
```

服务包包含 `cloud.json`、`snapshot.json`、Python 模块和提示资源。`snapshot.json` 记录服务代码清单及快照标识。完整 Agent 源码包使用 [README 中的归档命令](../README.md#发布包)。

## 准备 GPU 容器

使用独立的新目录生成 Docker 构建上下文：

```bash
python3 deployment/image/prepare_context.py --source . \
  --destination ../editing-agent-v2.0-image
```

构建目录包含 Dockerfile、安装器和依赖锁。`build-config.json` 指定 CUDA 基础镜像、Micromamba 版本、环境和模型路径；Dockerfile 使用 `BASE_IMAGE` 和 `MICROMAMBA_VERSION` 两个构建参数。需要本地构建时，从该目录运行：

```bash
cd ../editing-agent-v2.0-image
docker build \
  --build-arg BASE_IMAGE="$(python3 -c 'import json; print(json.load(open("build-config.json"))["base_image"])')" \
  --build-arg MICROMAMBA_VERSION="$(python3 -c 'import json; print(json.load(open("build-config.json"))["micromamba_version"])')" \
  -t editing-agent-env:v2.0 .
```

镜像提供预定义的运行环境。服务代码包和模型权重需要在运行时提供。内置节点启动程序安排 Qwen、DeepSeek 转接、SAM、AuK、Stable Audio 和 ACE-Step。完整 v2.0 的转录及听评还需提供 MOSS-Transcribe-Diarize 和 MOSS-Audio Thinking 服务。

## Azure Submitter 部署

以[提交配置样例](../config/cloud-submit.example.json)填写自己的计算资源、镜像清单、服务包位置、存储和认证环境。节点布局、镜像标识和实际部署配置须一致。部署使用的 Azure Submitter 由部署者安装；以下命令从仓库根目录运行。`AZURE_RUN` 指向其 `scripts/azure_run.py`，其余变量分别指向本次准备的文件。

```bash
python3 "$AZURE_RUN" --mode gpu -- bash submit_cloud_services.sh --config "$SUBMIT_CONFIG"
```

作业提供节点服务后，按[连接选项样例](../config/cloud-connect.example.json)配置个人凭据文件位置和端口。`MANIFEST` 是本次提交的 `deployment-manifest.json`，`CLOUD_CONFIG` 是服务包中的 `cloud.json`。发现程序根据实际作业生成连接配置：

```bash
python3 "$AZURE_RUN" --mode gpu -- python scripts/cloud/discover_connections.py \
  --deployment-manifest "$MANIFEST" --cloud-config "$CLOUD_CONFIG" \
  --connection-options "$CONNECT_OPTIONS" --subscription "$SUBSCRIPTION_ID" \
  --resource-group "$RESOURCE_GROUP"
```

用安装记录中的 Agent 主环境 Python 执行 `scripts/cloud/connections.py connect --config /path/to/ssh-config.json`。其 `status` 命令检查连接。连接目录中的 `client-config.json` 与 `connections.json` 对应该部署和实际端口，客户端运行时使用前者作为 `--config` 参数。仅在本地运行模型时，参见[本地服务命令](model-services.md)。

### 使用 Azure Submitter

提交前需要已通过镜像内 CPU 检查的镜像清单和目标虚拟集群的当前占用报告。镜像清单必须包含镜像地址、digest 和通过的检查结果，其 `deployment_id` 要与服务包一致。占用报告来自部署者的集群盘点，须涵盖全部未结束作业及本人占用。报告格式和时效规则见[提交脚本](../scripts/cloud/submission.py)。将两份文件的绝对路径分别填入提交配置的 `image_manifest` 和 `occupancy_report`。

如需自行生成镜像清单，将 [build-config.json](../deployment/image/build-config.json) 复制到私有目录，填写相同的部署 ID、自己的容器注册表、订阅、镜像名和新标签。以下命令假设 `SKILL_DIR` 指向已安装的 Azure Submitter，`IMAGE_CONFIG` 指向该私有配置。从仓库根目录执行：

```bash
python3 deployment/image/prepare_context.py --source . \
  --config "$IMAGE_CONFIG" --destination "$IMAGE_CONTEXT"
bash deployment/image/build_image.sh --config "$IMAGE_CONFIG" \
  --context "$IMAGE_CONTEXT" --output "$BUILD_RECORD"
```

`IMAGE_CONTEXT` 和 `BUILD_RECORD` 应为两个新的绝对路径。构建完成后，按 `$BUILD_RECORD/build-handle.json` 中的运行 ID 从 Azure Container Registry 导出该次构建的完整文本日志，保存为 `$BUILD_RECORD/build.log`。通过同一 Azure Submitter 环境收集检查结果。把输出清单路径填入私有提交配置，再按所选配额、GPU 数、节点数和运行时限核对服务配置与提交配置，在两处确认 `resource_selection_confirmed`。

```bash
python "$SKILL_DIR/scripts/azure_run.py" --mode gpu -- python deployment/image/collect_result.py \
  --config "$IMAGE_CONFIG" --build-record "$BUILD_RECORD" --manifest "$BUILD_RECORD/image-manifest.json"
python "$SKILL_DIR/scripts/azure_run.py" --mode gpu -- bash submit_cloud_services.sh \
  --config /absolute/path/to/cloud-submit.json
```

作业启动后，将 [cloud-connect.example.json](../config/cloud-connect.example.json) 复制到私有目录并填写自己的连接参数。使用 [discover_connections.py](../scripts/cloud/discover_connections.py) 的 `--deployment-manifest`、`--cloud-config`、`--connection-options`、`--subscription` 和 `--resource-group` 生成本部署的连接配置，其中 `--cloud-config` 指向服务包内的 `cloud.json`。在已有 Azure Submitter 环境中执行发现命令。客户端用 Agent 主环境的 Python 运行 `scripts/cloud/connections.py connect --config /absolute/path/to/ssh-config.json`，之后可使用生成的 `client-config.json`。
