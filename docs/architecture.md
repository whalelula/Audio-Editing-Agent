# 代码结构与 Python API

## 职责

| 目录 | 职责 |
| --- | --- |
| `speech_agent/audio/` | AudioSample、AudioClip、Playlist、源范围绑定的 MIDI、保存与 DSP |
| `speech_agent/execution/` | 每轮上下文、预算、工具执行、完成/回滚、会话协调 |
| `speech_agent/dsh/` | 官方 DSH 对话、原生会话保存、配置与上下文 |
| `speech_agent/models/` | 模型注册、客户端、服务生命周期、各模型运行与验证 |
| `speech_agent/perception/` | Qwen 后端选择、传输、限时进程和 OmniLens |
| `speech_agent/configuration/` | 配置读取、校验与路径解析 |
| `speech_agent/installation/` | 安装选择、安装事实、版本与依赖检查 |
| `speech_agent/interfaces/` | CLI、chat、HTTP 接口 |
| `dsh_plugins/` | 项目自有 TypeScript 插件；不修改官方 DSH 包 |
| `config/` | 默认、本机与 profile 配置 |
| `resources/prompts/` | persona、工具说明、模型 PE 文本 |
| `dependencies/` | 源码、Python、Conda 和系统工具锁定记录 |
| `skills/sound_editing_superpowers/` | 三模态共享方法、模态专长及模型选择规则 |

音频工程管理不可变音频、派生 MIDI 与播放状态。MIDI 绑定一个 sample/render 及源帧范围，不能改变或绑定到新音频。`TurnContext` 把预算、观察、评审与状态保存在 `turns/<id>/`；`OperationLog` 保存模型和 DSP 生成关系。`TurnRunner` 是 run/chat 共用的一轮执行入口，负责等待进行中的调用、完成或恢复播放状态，候选音频与诊断保留。

`SessionCoordinator` 协调音频工程与官方 DSH 会话；`SessionStore` 只处理目录、元数据和锁。会话切换保留同一个 DSH 进程与 HTTP 后端，调用通过会话 ID 和代次校验，过期调用不能写入新工程。独立 fork 与会话拥有的子 Agent 采用不同删除规则。

`audio/types.py` 不依赖 DSH、HTTP 或模型进程。DSP 接收 clips 与明确输出参数，不接收整个 Project。execution/dsh 不反向导入 CLI/chat/HTTP；接口层负责组装后端。

## 音频对象

- `AudioSample` 是不可变的音频素材，来自输入、参考音频或模型/DSP 输出；编辑产生新素材，保留原素材。
- `AudioClip` 是素材的一次播放使用，保存源内范围、开始位置、音量、速度和音高。多个 Clip 可以引用同一素材并使用不同属性。
- `Playlist` 是工程唯一的播放安排，决定哪些 Clip 进入最终输出；重叠部分相加，间隔保留静音。导入或生成素材本身不会自动将它加入播放。

所有新建工程从空 Playlist 开始，不预留输入音频的静音时长。主输入只导入资产并记录为 `original_sample_id`；目标参考记录为 `reference_sample_id`。Agent 通过 `playing_add` 显式加入输出片段，首次加入的素材决定输出采样率和声道数。后续轮次继承已接受的编排；每轮开始保存 `before.json`，不自动生成比较音频。显式完成时接受修改；取消或未完成时依据快照恢复原播放状态，保留已经生成的候选及记录。分析任务可以不导出音频；音频编辑任务的导出必须对应当前 Playlist。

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

DSP 插件的 `dsp_apply` 将这些处理固定到新的 AudioSample；Playing 修改属性则只影响播放。两者共用 `process_sample`，保持原采样率、声道数及浮点幅值，不自动归一化。直接调用 `process_sample(sample, source_offset=2, source_end=6, gain=2)` 可得到数组；变速、变调还需提供安装记录中的 `ffmpeg_path`。DSP 不依赖 Agent，也不计入模型调用额度。

工具 API 使用明确的轮次上下文，同样不启动 DSH：

```python
from speech_agent.execution import TurnContext
from speech_agent.execution.tools import ToolExecutor

config = {'model_services': {'enabled': []}}
context = TurnContext.create(project.root, 'Inspect and export')
executor = ToolExecutor(project, config, context=context)
try:
    state = executor.call('playing_inspect', {})
    render = executor.call('mixing_render', {})
finally:
    executor.close()
```

用 `executor.call('dsp_apply', {'sample_id': sample_id, 'source_end': 3, 'gain': 2})` 生成新素材，不改变 Playlist。替换播放源时，`playing_update` 可同时设置 `source_id` 和新的播放属性，避免重复应用素材中已固定的效果；`playing_replace` 保留原属性，新素材不足以容纳原起终点时整次失败。

`audio/process.py` 管理 FFmpeg 的超时、取消与进程回收。ToolExecutor 为每轮持有独立处理实例，取消不等待工程锁；正在执行的工具退出后，原有轮次机制才恢复 Playlist。直接 Python 渲染也会在异常或中断时回收子进程。禁用公开 DSP 插件不影响 Playing 使用底层处理。

模型客户端 `speech_agent.models.EngineManager` 可直接连接已经启动的模型服务，不启动 DSH。`close()` 只关闭本次客户端；模型加载、借用与退出归 `models.lifecycle.prepared_model_services` 管理。真实验证入口见 [模型验证](model-validation.md)。

## 增加模型与工具

1. 在 `models/<name>/` 放置模型运行、契约、PE、资源检查与真实验证代码。
2. 在 `models/registry.py` 显式注册一个 `ModelSpec`：模型名、延迟加载入口、操作/参数、配置类型/默认值、`InstallationSpec`、检查与来源信息钩子，以及 `ValidationSpec`。配置、安装选择、服务启动、worker 分发和 `models validate --engine all` 均从此处取得支持列表。
3. 安装所需源码、Python 和依赖锁加入 `dependencies/`；安装不会自动获取模型权重。需要真实验证音频时设置 `ValidationSpec.requires_audio=True`。
4. 在 `execution/registry.py` 注册 `ToolSpec`：名称、domain、schema、handler 和所需模型，并在 ToolExecutor 添加对应处理方法。描述写入 `resources/prompts/plugins/`，描述文件不能另设参数 schema。
5. 更新所需 profile / skill 并加入行为回归。`tests/test_registries.py` 和 `tests/test_model_validation.py` 已用测试模型检查注册后的配置、安装、worker 和验证选择，无需修改通用分支。

注册表仅使用轻量元数据，读取配置时不会导入 Torch 或加载权重。没有动态插件发现、旧导入别名或旧工程迁移层。
