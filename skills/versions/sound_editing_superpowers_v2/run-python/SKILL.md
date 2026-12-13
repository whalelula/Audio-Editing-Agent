---
name: run-python
description: Use when inspecting project state, measuring waveforms, applying DSP/waveform edits, arranging Playlist clips, or rendering the mix with run_python.
---

# Project Python (`run_python`)

Use `run_python(code=...)` for numerical analysis, waveform processing, Playlist clip operations, and rendering the mix:
- Inspect state: `project.snapshot()`, `s = project.sample(sid)` (`.data`, `.sample_rate`, `.sample_id`).
- Process waveforms: `process_sample(sample, source_offset=..., source_end=..., gain=..., playback_rate=..., pitch_semitones=...)` or NumPy/SciPy/soundfile, then `sf.write('edit.wav', data, rate, subtype='FLOAT'); sid = project.import_asset('edit.wav').sample_id`.
- Arrange Playlist: `project.add_clip(sid, position=..., source_offset=..., source_end=..., gain=..., playback_rate=..., pitch_semitones=...)`, `project.update_clip(cid, ...)`, `project.replace_clip(cid, [sid])`, `project.remove_clip(cid)`.
- Render mix: `result = render_mix()` returns `render_id` for `workflow_finish(render_id=...)`.
- Always assign compact JSON measurements or IDs to `result`.
