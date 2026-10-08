# 音乐分析实际验证

日期：2026-10-08。分支：`feat/music-perception-infra`。MuScriptor/MOSS 是分析证据，不是质量裁判；删除旧评审接口不等于解决了模型的准确性问题。以下容量、真实推理、数值比较与 DSH 结论分开记录，不把模拟测试或完整生成当成音乐准确。

原始 JSON、模型 trace、输入音频、派生 MIDI、原生 DSH 会话和日志保存在忽略提交的 `.runtime/music-validation/`；公开文档仅保存条件和结果，不包含私人配置、凭据或模型生成歌词。安装记录中原有四模型源码、DSH 依赖与 FFmpeg 复用长期保留的 `all_modality/.runtime`，自身插件编译、服务状态和输出独立；MuScriptor/MOSS 为新增依赖。

## MuScriptor 实际推理

固定源码 `7f213afecf23bd6a1b8672aa223690ee9807cefb`，本地 muscriptor-large FP32 权重，下载 revision 未知；Python 3.10.21，官方 16 kHz channel-mean 重采样/下混，5 秒窗口、batch 1、CFG 1、确定性解码、prelude forcing、strict EOS，CUDA FP16 autocast，不使用 PE。

| 检查 | 实际结果 |
| --- | --- |
| 真实音乐 5 / 15 秒 | 生产后端完整返回 15 / 49 个估计音符 |
| 12 秒受控合成键盘样本：原始 / 删除音符 / 升两半音 | 人工构造真值 9 / 6 / 9，生产估计 10 / 7 / 11；移调样本去掉 2 个填充区起音并裁边 1 个尾音 |
| 音高及 50 ms 起音比较 | 对各自真值匹配 8 / 5 / 5；结束容差放宽至 30 秒用于观察起音，不能当成结束准确 |
| 默认严格起止比较 | onset 0.05 秒，offset max(0.05 秒, 参考时长×0.2)，匹配 3 / 3 / 0；不自动对齐或移调 |
| 跨 5 秒窗口音符 | 原始真值 4.8–6.1 秒，预测 4.79–6.15 秒，保留为一个音符 |
| 原始加载 | 6.407 秒；Torch peak allocated 10520.8 MiB、reserved 10644 MiB |
| 生产取消 / 超时 / 重载 | 取消 0.486 秒后已卸载；强制超时也卸载；随后两次请求重新加载，load_count 至 2 / 3，最终 worker 释放 |

证据：`muscriptor-probe.json`、`muscriptor-controlled-probe.json`、`muscriptor-backend-probe.json`、`controlled-numeric-evidence.json`。真值独立保存于 `controlled-truth.json`，未提供给盲测模型问题。

这只是一个合成键盘样本，不是自然音乐基准。模型多次标为 clean_electric_guitar，存在假阳性、漏音、起止误差与窗口/裁切敏感性。更早的 2–11 秒 crop 在原始 Mu trace 与生产结果中均完整返回 0 音符，记录 `tool-product-first-probe.json`；因此空 MIDI 不证明静音。不能将后续非空结果掩盖此前漏检。

## 源范围、MIDI 与缓存

真实注册工具以 1 秒前缀加原始 12 秒波形的输入，明确选 1–13 秒，音频片段与原 12 秒逐样本一致。MuScriptor 完整输出 10 个估计音符，全部 source 时间只增加一次 1 秒，JSON 与 SMF 可读；局部 query 返回与范围重叠的音符。

实际工具调用还包括 energy/spectral 瞬态、envelope、MOSS 原生有序 A/B 和无音频的 `workflow_finish` 证据引用。9 次工具调用只执行 2 次真实引擎推理，重复请求、下一轮和重新打开后的缓存均无额外引擎调用。保存后重新打开仍能读取完整 MIDI/观察。证据：`tool-product-offset-probe.json`。复制、取消后完整资产保留与边界拒绝也由行为测试覆盖。

MIDI 绑定不可变 sample/render 及原帧范围。改变音频须产生新的分析，不能重绑旧 MIDI；不提供外部 MIDI 导入、编辑、重合成。所有 MIDI/DSP 时间已经是 source seconds；MOSS 回答中的时间保持每侧 excerpt seconds，报告时使用对应 source offset 一次。

## MOSS 单卡容量与生命周期

固定 MOSS 参考 `ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e`、OpenMOSS SGLang moss-audio `c28a945853c7fee357f55d976b8abce51874bd94`、权重 `fce7f8304e96cc2d3398b8106456cbb2ecec3139`；Python 3.12.15、Torch 2.9.1、BF16、TP1，无量化/CPU offload/PE。配置 context 4096、KV token pool 4096、max_running_requests 1、chunked prefill 2048、mem_fraction_static 0.8、禁用 CUDA graph 与 piecewise graph、conv_chunksize 1，保留官方完整 audio_config；temperature 0、最多 1024 新 tokens。

| 检查 | 实际结果 |
| --- | --- |
| 输入容量 | 5、15、29.9 秒单输入；29.9+29.9 秒 A/B；不同长度 A/B |
| 重复 | 一次冷启动及 10 次 warm 重复，总计 15 次推理，均正常 stop，无 OOM |
| 原始加载 / 推理时间 | 冷加载 56.1456 秒；单次 2.115–3.883 秒 |
| nvidia-smi 整卡 | RTX4090 GPU6：peak used 19245 MiB，minimum free 4848 MiB（4.73 GiB） |
| Scheduler 软件峰值 | Torch max allocated 19345240064 bytes（18.02 GiB），max reserved 19700645888 bytes（18.35 GiB） |
| 软件内存分项 | 服务报告 weight 17.0 GiB、KV 0.56 GiB、graph 0；与驱动整卡使用量统计口径不同 |
| 生产后端 | 冷加载 24.367 秒；5 / 15 / A+B 29.9 秒完整生成；正常调用复用同一次加载 |
| 生产取消 / 超时 / 重载 | 取消 0.249 秒，owned process group 无存活进程；强制超时同样回收；后续 load_count 2 / 3 |
| 最终关闭 | host.close 返回时 owned process group 已无存活后代 |

原始容量证据 `moss-tp1.json`，采样 990 次；软件峰值按 scheduler PID 保存于 `moss-tp1-allocator/`。表中 nvidia-smi 为整卡数据，不冒充单进程独立峰值。另在 case-03 冷加载与推理期间，逐进程监测记录 GPU7 scheduler PID1267292 峰值 19106 MiB，证据 `moss-blind-process-peak.json`；依据时间、显卡及当时唯一 SGLang scheduler 推断为 MOSS，退出前未保存父进程树，因此归属不是已记录的父子关系证明。这是后续独立监测，不能回填为原始 15 次容量实验的进程峰值。所有实际请求完成且空余超过约 1 GiB，故采用验证过的 TP1；无需实施未经验证的 TP2 调度。此结论只适用于上述配置与测试范围，其他作业占卡、并行请求或更长 context 不受保证。

生产验收以 `moss-backend-probe.json` 在 `d786871` 的最终记录为准。`moss-backend-probe-initial.json` 保留关闭竞态修复前记录，不能代替最终成功证据。当前注册工具测试因另一用户占用 GPU6 而明确配置 MuScriptor GPU6、MOSS GPU7，配置目标为两张卡；后续按进程检查发现 MuScriptor 默认 CUDA device 另有占用，见下节。没有自动驱逐其他工作。

MOSS 解释仍不可靠：原始 5 秒描述男性人声，生产 5/15 秒描述独奏钢琴及无人声；生产 A/B 又称 A 女性/B 男性，独立 Qwen 描述 A 男性/B 女性。输入顺序和 native template 已检查，原始/生产 token 差与文字 prompt 差一致，没有定位到传输缺陷。没有人工音乐标注，因此不判断哪方正确，也不把 prompt 改动当成已证实原因。instrument、tempo、人声与 A/B 归属均需与独立证据比较并披露冲突。

## MuScriptor 默认 CUDA device 缺陷

盲测第 3 例的逐进程监测发现，配置为 GPU6 的 MuScriptor worker 在 GPU6 使用 11074 MiB，另在默认 GPU0 使用 346 MiB；加上 MOSS GPU7，实际涉及三张卡，违反新增模型最多两卡要求。旧加载方式只把 device 传给模型，而官方 accelerator 同步使用当前 CUDA device，默认仍可为 0。

修复只在加载模型前为显式 `cuda:N` 设置当前 CUDA device，保留裸 `cuda` 与 CPU 行为，不改变官方源码、精度、预处理或推理参数。针对回归调用真实 adapter 与官方同步 helper，仅替换 CUDA 外部副作用和大模型加载；修复前 cuda:6 得到 touched=[0,6] 而失败，另两例通过；修复后 MuScriptor/音乐工具/worker import 聚焦 36 passed（10.66 秒）。修复后实际重新加载与推理的逐进程检查通过：worker 仅在配置的 GPU6，preload 11046 MiB、5 秒推理 11072 MiB、12 秒推理 11074 MiB，无 GPU0 context；两次完整生成分别为 15 / 10 音符，最终 worker 释放。证据 `muscriptor-device-isolation.json`。该结论来自真实模型及逐进程检查，模拟回归单独用于防止缺陷再出现。

## 敲击数值对照

原始 / 输出：energy candidates 29 / 4，spectral candidates 31 / 7，证据 `knocking-dsp.json`。用户原始约 28、输出 4 的外部人工事实留在实验评价侧，不输入盲测问题。两个检测器的候选数不同，尤其输出 4 与 7 必须同时保留；它们不能直接充当精确敲击次数。模型听音也可能漏数，音色相近或广泛描述相同不能证明事件被保留。

## 中性 DSH 盲测

四个配对仅使用通用 case-01…04/A.wav/B.wav 身份、同一个中文分析要求，不提供预期修改或数量。模型自行选择可用观察与数值工具；评价侧另存真值和配对类型。没有修改/生成音频要求，不设置自动质量门槛。前三例已有实际完成记录，第四例首次在 DSH 前启动失败，减少 MOSS 可用性后同题重测已实际完成。真实模型输出及 DSH 自主结论均保留，没有按期望答案替换。

| 配对 | 实际结论与支持 | 已观察到的叙述限制 |
| --- | --- | --- |
| case-01，相同音频 | completed / exit 0；全 12 秒 gain=1、残差 RMS/max error=0，估计 MIDI 10/10 完全匹配，支持相同 | 披露了模型冲突，但结尾“全部独立证据一致”过强；Qwen 对旋律描述仍不一致 |
| case-02，删除音符 | completed / exit 0；发现三处 B 数字静音、A 有声；测过的保留段残差为 0；拒绝 Mu 对静音段的假音符，并披露 MOSS/Qwen 冲突 | 实际逐样本检查约 10/12 秒，结尾“其余全部逐样本一致、排除变速”超出已测范围 |
| case-03，升两半音 | completed / exit 0；正确报告约 +2 半音，候选起音网格及包络相近；拒绝 MOSS 初次“B 静音” | 将重构的 9 音序列说成 Mu 精确输出，实际估计为 10/11；将 count 差归因于过分割仍有未经逐音确认的推断 |
| case-04，敲击原始/输出，重测不启用 MOSS | completed / exit 0；拒绝事件完整保留，发现显著稀疏化；energy 29/4、spectral 31/7、Mu drum 28/4 均标明为估计，并披露 Qwen 冲突 | 早段将估计比例写成“约 7/8 声学事件缺失”，虽结尾有候选/估计限制，精确损失比例仍未经验证；“四种方法均 4 个”也过强，频谱实际 7 个 |

case-01/02 driver 用时 144.583 / 159.662 秒。case-03 driver 用时 381.604 秒包含发现 CUDA 默认设备占用后的控制器暂停，不能当作模型推理耗时。前三例运行前未修复该资源缺陷；case-04 在真实隔离检查通过后首次启动，20.439 秒退出 2、无完成报告；另一个用户随后占用 GPU7 约 8.3 GiB，MOSS 加载 OOM，失败 scheduler 已回收。原始单卡容量结论只对应当时空闲条件，不能保证后来共享卡上的加载。没有停止其他用户任务。控制器显式关闭此重测配置中的 MOSS 与 `omni_music_analyze`，保留同一中性问题和其余可用工具进行 case-04 重测，保存 `case-04-guidance-mu-only-result.json`，128.459 秒 completed / exit 0；这不是相同完整 profile 下的成功，也不是程序自动降级。

## 自动检查与边界

Task4 完整 `python -m pytest -q` 实际结果：1020 passed、1 skipped、1 failed（351.82 秒），唯一失败是已删除 review 链后 `test_omni_startup` 的旧模拟断言。仅修正该 fixture，随后 startup/chat/turn_service 23 passed；该次 fixture 修正未改变生产代码，未重复整套测试；之后 Task5 新增上述 CUDA device 修复并单独验证。不能将历史完整命令改写为全绿，也不能声称覆盖了后续修复。

当前指导文档与工具文本的实际聚焦检查：`tests/test_sound_skills.py tests/test_tool_description_delivery.py tests/test_plugin_configuration.py tests/test_music_tools.py`，46 passed，62.47 秒，2 项已有 FastAPI/Starlette 弃用提醒。测试使用真实官方 DSH、模拟外部 LLM，验证技能/插件文本与工具 schema 的实际传递、配置及音乐工具行为；不证明自主判断准确。

CUDA device 修复后的 MuScriptor/音乐工具/worker import 检查 36 passed；摘要描述校正后的 plugin configuration/MuScriptor 检查 25 passed（9.06 秒，仅两项既有提醒）。

控制器随后在生产代码 `946592d`（文档补充提交 `077944c`）运行完整 `python -m pytest -q`：1024 passed、1 skipped、2 项已有 FastAPI/Starlette 弃用提醒，347.96 秒，日志 `.runtime/music-final-pytest.log`。这次完整结果覆盖此前 MuScriptor CUDA device 修复，保留上文失败测试的历史记录。独立最终审查之后的六项修正另行运行相关回归，不能把修正之前的完整结果当作这些后续改动的验证。

最终审查修正的相关回归：`tests/test_moss_music.py tests/test_music_tools.py tests/test_muscriptor.py tests/test_task_completion.py tests/test_completion_contract.py tests/test_turn_service.py tests/test_turns.py`，107 passed，16.82 秒，仍仅上述两项已有提醒。MOSS 启动环境测试使用真实本地替代子进程，验证父进程 numeric/UUID/MIG 可见设备映射、单卡隔离、未设置掩码及无效/不可用掩码拒绝，不启动真实 GPU。混合 selector 类型、重复或重叠 UUID 前缀均保守拒绝，避免设备别名；这不是新的容量测量。DSP 摘要保留两个瞬态检测总数、包络候选与峰值总数、最多 8 条测量及截断/受限标记；历史观察依据持久化时间排序，当前状态优先，完成报告和重新打开后的上下文均保留有效测量。MuScriptor 测试源码改从安装记录或 `MUSCRIPTOR_TEST_SOURCE` 读取，不再绑定本机源码路径。

在六项修正提交 `0fa03f2` 上再次执行完整 `python -m pytest -q`：**1051 passed、1 skipped、2 项原有依赖弃用提醒，426.03 秒**，日志 `.runtime/music-final-review-fix-pytest.log`。独立复核确认 I1 与 M1–M5 全部解决，修正范围内没有新增问题。审查记录和失败后修复的相关测试日志保存在 `.runtime/music-validation/final-review-evidence/`；实现决策记录为 `.runtime/music-validation/implementation-decisions.json`。此后仅更新验证说明和清理临时审查文件，运行代码不变。

Task4 native build/typecheck 与 wire schema 检查已通过；控制器最终 native build/typecheck 同样通过，依赖来自 all_modality；MuScriptor 与 MOSS 的新增专用依赖保持各自独立。

## 暂停服务的恢复

AuK 在 GPU7 首次重启因另一用户约 8.3 GiB 占用而加载 OOM；用户当时明确允许暂时停止，失败自有进程已回收，没有终止外部工作。用户随后告知 GPU7 空闲并要求验证 AuK，控制器已从 `all_modality` 在 GPU7 恢复：加载 23.75 秒后 ready、loaded=true、configuration_matches=true。实际 `instruct_tts` 使用文本“今天的测试已经完成”，PE 与生成共 5.165 秒，输出 4 秒、24000Hz、单声道 FLOAT、有限采样值、peak 0.8854；独立 Qwen 转写“今天的测试已经完成。”与请求一致。推理复用已加载服务，结束后仍 ready，证据 `.runtime/auk-restoration-validation/report.json`。

Stable Audio 已从 `all_modality` 在 GPU6 恢复，25.939 秒后 phase=ready、loaded=true、configuration_matches=true，证据 `.runtime/all-modality-restored-services.json`。最终状态 `.runtime/final-service-status.json` 确认 AuK 与 Stable Audio 均 ready、loaded 且配置匹配；仅 ACE-Step 继续按授权暂停。
