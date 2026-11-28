# 代码结构与 Python API

## 职责

| 目录 | 职责 |
| --- | --- |
| `speech_agent/audio/` | AudioSample、AudioClip、Playlist、源范围绑定的 MIDI、保存与 DSP |
| `speech_agent/execution/` | 每轮上下文、预算、工具执行、完成/回滚、会话协调 |
| `speech_agent/dsh/` | 官方 DSH 对话、原生会话保存、配置与上下文 |
| `speech_agent/models/` | 模型注册、客户端、服务生命周期、各模型运行与验证 |
| `speech_agent/perception/` | 音源与渲染定位、Qwen 传输、专家听评、BeatThis 拍点和波形特征 |
| `speech_agent/configuration/` | 配置读取、校验与路径解析 |
| `speech_agent/installation/` | 安装选择、安装事实、版本与依赖检查 |
| `speech_agent/interfaces/` | CLI、chat、HTTP 接口 |
| `dsh_plugins/` | 项目自有 TypeScript 插件；不修改官方 DSH 包 |
| `config/` | 默认、本机与 profile 配置 |
| `resources/prompts/` | 插件工具说明、模型 PE 文本 |
| `dependencies/` | 源码、Python、Conda 和系统工具锁定记录 |
| `dsh_plugins/roles/` | 两层 DeepSeek 会话各自的身份说明与技能，随插件打包；worker 可按调用启用 Qwen 感知 |

音频工程管理不可变音频、派生 MIDI 与播放状态。MIDI 绑定一个 sample/render 及源帧范围，不能改变或绑定到新音频。`TurnContext` 把预算、观察、评审与状态保存在 `turns/<id>/`；`OperationLog` 保存模型操作的输入与输出。`TurnRunner` 是 run/chat 共用的一轮执行入口，负责等待进行中的调用、完成或恢复播放状态，候选音频与诊断保留。

`SessionCoordinator` 协调音频工程与官方 DSH 会话；`SessionStore` 只处理目录、元数据和锁。会话切换保留同一个 DSH 进程与 HTTP 后端，调用通过会话 ID 和代次校验，过期调用不能写入新工程。独立 fork 与会话拥有的子 Agent 采用不同删除规则。

`audio/types.py` 不依赖 DSH、HTTP 或模型进程。DSP 接收 clips 与明确输出参数，不接收整个 Project。execution/dsh 不反向导入 CLI/chat/HTTP；接口层负责组装后端。

## 音频对象

- `AudioSample` 是不可变的音频素材，来自输入、参考音频或模型/DSP 输出；编辑产生新素材，保留原素材。
- `AudioClip` 是素材的一次播放使用，保存源内范围、开始位置、音量、速度和音高。多个 Clip 可以引用同一素材并使用不同属性。
- `Playlist` 是工程唯一的播放安排，决定哪些 Clip 进入最终输出；重叠部分相加，间隔保留静音。导入或生成素材本身不会自动将它加入播放。

所有新建工程从空 Playlist 开始，不预留输入音频的静音时长。主输入只导入资产并记录为 `original_sample_id`；目标参考记录为 `reference_sample_id`。Agent 在 `run_python` 中用 `project.add_clip()` 显式加入输出片段，首次加入的素材决定输出采样率和声道数。后续轮次继承已接受的编排；每轮开始保存 `before.json`，不自动生成比较音频。显式完成时接受修改；取消或未完成时依据快照恢复原播放状态，保留已经生成的候选及记录。分析任务可以不导出音频；音频编辑任务的导出必须对应当前 Playlist。

## 不启动 DSH 的音频操作

```python
from speech_agent.audio import Project

project = Project.create('runs/python-audio', 'input.wav')
clip = project.add_clip(project.original_sample_id)
project.update_clip(clip.clip_id, gain=0.5)
result = project.export()
print(result['path'])
```

该目录必须为新目录或空目录。原素材保留，播放属性在导出时生效。也可直接构造 `AudioSample`、`AudioClip`、`Playlist`，通过 `render_clip` / `render_clips` 得到数组；不需要工程或 Agent。

`source_offset` 与可选的 `source_end` 都是原素材内的秒数，先截取该范围，再变速、变调。`source_end=None` 表示素材末尾，也可用于取消已有尾部裁切。时长为 `(有效终点 - source_offset) / playback_rate`；`position` 单独表示 Playlist 上的开始位置。当前工程格式为 v6，只接受 v6；旧格式拒绝打开且不迁移。

```python
project.update_clip(clip.clip_id, source_offset=2, source_end=6, gain=0.5)
```

## 工程中的 run_python

router 的脚本绑定根工程。每次委派的 DeepSeek worker 使用自己的工程。每次调用从已保存状态打开，在全新的 Python 解释器运行。局部变量仅在本次脚本中有效，后端在成功时保存更改。异常或超时会放弃本次临时素材及片段修改。脚本将 JSON 可表示的数值、字典或 ID 赋给 `result`。

下面的代码可作为 `run_python` 的 `code`，适用于带输入音频的新工程。它测量原素材的采样峰值和 RMS，并将音量减半的片段加入 Playlist。

```python
source = project.sample(project.original_sample_id)
data = source.data.astype(np.float64)
clip = project.add_clip(source.sample_id)
project.update_clip(clip.clip_id, gain=clip.gain * 0.5)
result = {
    "sample_id": source.sample_id,
    "start_seconds": 0,
    "end_seconds": len(data) / source.sample_rate,
    "peak": float(np.abs(data).max()),
    "rms": float(np.sqrt(np.mean(data ** 2))),
    "clip_id": clip.clip_id,
}
```

在**下一次调用**中可执行 `result = project.snapshot()["playlist"]["clips"]` 检查保存的增益。若需要生成新的波形，可以使用 NumPy、SciPy 和 soundfile。下面示例将原素材每个声道的均值移除，保存为独立素材，返回可用于试听或编排的 ID。

```python
source = project.sample(project.original_sample_id)
data = source.data.astype(np.float64)
sf.write("edit.wav", data - data.mean(axis=0), source.sample_rate, subtype="FLOAT")
result = project.import_asset("edit.wav").sample_id
```

`process_sample(source, source_offset=2, source_end=6, gain=0.5)` 可处理符合该范围的素材并返回数组。变速、变调使用安装记录中的 FFmpeg。单纯改变播放属性可以直接使用 `project.update_clip()`，自动化与交叉淡化分别使用 `project.set_clip_automation()`、`project.set_crossfade()`。

在一次工具调用中执行 `result = render_mix()`，后端按当前 Playlist 渲染并登记本轮 `render_id`。worker 还收到该私有混音的 `sample_id`，用 `deliver_worker_audio` 选择要发布的素材。router 在根工程采用素材、完成编排后，使用根工程的当前 `render_id` 调用 `workflow_finish` 交付 `output.wav`。在后续 Python 调用中，将已登记的 ID 赋给 `rid`，可用 `data, rate = sf.read(f'/project/renders/{rid}.wav')` 检查该次渲染。需要把根混音交给 worker 听评时，可用 `project.import_asset(f'/project/renders/{rid}.wav').sample_id` 将其登记为可委派的素材。播放状态变化后需要再次渲染。脚本接口见[工程 Python 工具说明](../resources/prompts/plugins/python/system.md)。

模型客户端 `speech_agent.models.EngineManager` 可直接连接已经启动的模型服务，不启动 DSH。`close()` 只关闭本次客户端；模型加载、借用与退出归 `models.lifecycle.prepared_model_services` 管理。真实验证入口见 [模型验证](model-validation.md)。

## 增加模型与工具

1. 在 `models/<name>/` 放置模型运行、契约、PE、资源检查与真实验证代码。
2. 在 `models/registry.py` 显式注册一个 `ModelSpec`：模型名、延迟加载入口、操作/参数、配置类型/默认值、`InstallationSpec`、检查与来源信息钩子，以及 `ValidationSpec`。配置、安装选择、服务启动、worker 分发和 `models validate --engine all` 均从此处取得支持列表。
3. 安装所需源码、Python 和依赖锁加入 `dependencies/`；安装不会自动获取模型权重。需要真实验证音频时设置 `ValidationSpec.requires_audio=True`。
4. 在 `execution/registry.py` 注册 `ToolSpec`：名称、domain、schema、handler 和所需模型，并在 ToolExecutor 添加对应处理方法。描述写入 `resources/prompts/plugins/`，描述文件不能另设参数 schema。
5. 更新所需 profile / skill 并加入行为回归。`tests/test_registries.py` 和 `tests/test_model_validation.py` 已用测试模型检查注册后的配置、安装、worker 和验证选择，无需修改通用分支。

注册表仅使用轻量元数据，读取配置时不会导入 Torch 或加载权重。没有动态插件发现、旧导入别名或旧工程迁移层。
