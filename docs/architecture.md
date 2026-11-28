# 音频工程

`AudioSample` 保存原始或生成的音频。`AudioClip` 引用素材并记录播放位置、裁切范围、速度和增益。`Playlist` 决定最终听到的内容。导入素材后需将片段加入播放列表，首次加入的素材决定输出采样率与声道数。

用项目主环境的 Python 可直接创建工程并导出半幅录音。`runs/python-example` 应是新的或空的目录。

```python
from speech_agent.audio import Project

project = Project.create("runs/python-example", "example/input.wav")
clip = project.add_clip(project.original_sample_id)
project.update_clip(clip.clip_id, gain=0.5)
print(project.export()["path"])
```

在 Agent 中，`run_python` 使用当前角色绑定的工程，`render_mix()` 登记当前混音。router 在根工程采用候选并交付导出，worker 在独立工程中编辑。参见 [DSH 角色](dsh.md)。
