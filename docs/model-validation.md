# 模型与会话验证

## 注册模型实际推理

使用当前安装记录中的解释器、源码与本地权重，确认所选 GPU 空闲后执行：

```bash
# 默认仅验证 model_services.enabled 中的模型
./run models validate --audio /path/speech.wav --device cuda:5 \
  --output-dir .runtime/validation/models-new

# 验证注册表中的全部模型，包括未启用的模型
./run models validate --engine all --audio /path/speech.wav --device cuda:5 \
  --output-dir .runtime/validation/all-models-new

# 单独验证；纯生成模型不要求输入录音
./run models validate --engine stable_audio --device cuda:5 \
  --output-dir .runtime/validation/stable-new
```

`cuda:5` 是示例，须按当前可见设备选择。省略 `--device` 时沿用各模型配置；显式指定时同时设置模型的全部设备字段，包括 SAM 的 `judge_device`。`--engine all` 从模型注册表选择全部模型，不等同于默认 enabled。选中的模型必须已安装并配置完整权重，命令不会下载或安装。

每个模型顺序运行，使用新服务目录与随机本机端口，不连接默认服务。检查包含真实加载、借用同一实例、推理、借用者退出保留实例，以及所有者退出停止。所有清理均受实例身份约束，原有服务不受影响。推理失败仍保存报告、日志和已生成文件；不会自动重试生成。

| 模型 | 实际调用与检查 |
| --- | --- |
| SAM | 从输入分离 `speech`，保留配置中的时间定位和候选数；检查 target/residual、候选文件、48 kHz 单声道与源时长 |
| AuK | 配置的 Qwen 实际转录，DeepSeek PE 后编辑为 happy 情绪；检查非空、有限的 24 kHz 单声道结果，不强制与源长度相同 |
| Stable Audio | DeepSeek PE 后生成 4 秒雨声；检查 44.1 kHz 双声道与请求时长 |
| ACE-Step | DeepSeek PE 后生成 10 秒无演唱钢琴；检查 48 kHz 双声道与请求时长 |
| MuScriptor | 对短输入转录；检查完整覆盖、有限有界音符和 excerpt 时间，不评分准确性 |
| MOSS | 中性问题观察短输入；检查完整生成、非空回答和输入覆盖，不评分准确性 |

输入录音最多复制前四秒到新的 `source.wav`，仅用于短验证，原文件不修改。报告记录实际帧数，不把文件名当作时长。生成音频检查可解码、非空、有限值与 FLOAT WAV 格式，SAM 不要求 target+residual 逐点重构原音频。通过这些检查不代表听感、文字或音符准确，也不代表编辑质量满足要求。音乐准确性、30 秒容量、A/B、取消/超时/重载、源 offset 和缓存另见[音乐分析说明](music-analysis.md)。

输出目录必须不存在或为空。`report.json` 汇总本次命令的结果、源码/权重来源与环境；`<model>/result.json` 保存单模型结果，`<model>/services/` 保存私有服务配置与日志。AuK 转录另有 `qwen.log`。缺少本地下载记录的权重版本记为未知，不从锁文件推定。日志、候选、JSON 和 WAV 均保留。退出码 0 表示所有选中检查通过，2 表示验证失败或参数错误。

## 正式会话和自动检查

```bash
speech_env_prefix="$("$(conda info --base)/bin/python" scripts/resolve_environment.py)"
conda run --no-capture-output --prefix "$speech_env_prefix" python -m pytest -q
/path/to/recorded/node dsh_plugins/typecheck.mjs .runtime/packages/dsh-0.2.0-rc.2
/path/to/recorded/node dsh_plugins/build.mjs .runtime/packages/dsh-0.2.0-rc.2
```

Node 路径取所选 `installation.json` 的 `tools.node_path`。TypeScript 检查与构建共用 `entries.mjs` 发现入口，只构建项目自有插件。

`tests/test_shared_harness.py`、`test_native_sessions.py`、`test_native_subagents.py` 使用已安装的真实官方 DSH 和实际 Python HTTP/音频保存，Messages 回复由本地确定性服务提供。覆盖多轮、A→B→A、原生 fork、删除父会话后恢复分支、取消、等待在途调用和过期身份拒绝。它们不依赖真实云端 LLM 的临时回答，也不冒充音频模型推理。

`test_audio_api.py` 验证不启动 DSH 的音频、工具与模型客户端使用。`test_model_bootstrap.py`、`test_model_services.py` 检查轻量进程生命周期；`test_model_validation.py` 检查注册驱动选择、输出保护、失败保留报告和外部服务保留。真实权重推理由上述 CLI 单独完成。

每次验证使用新的 `.runtime/validation/` 子目录保存日志、音频和报告，不覆盖已有记录，也不将这些产物或单次验收报告提交到 `docs/`。报告应注明实际代码版本、执行命令和结果；历史通过记录不能代替当前版本的验证。
