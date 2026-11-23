---
name: dsp-apply
description: Use when calling dsp_apply to bake deterministic bounds, gain, speed, or pitch into a new reusable AudioSample.
---

# dsp_apply

Create a new immutable AudioSample by applying deterministic DSP (trim bounds, gain, speed, pitch) to an existing AudioSample.

## Usage rules

- Use `dsp_apply` only when a **reusable processed asset** or **model input** is needed. For playback-only changes (gain, rate, pitch, bounds, position), use Playing tools (`playing-update` / `playing-add`) directly.
- `dsp_apply` reads the **AudioSample**, not a Clip's current Playlist settings.
- Bounds are in source seconds; speed changes duration independently of pitch.
- Record all baked parameters explicitly so `arranging-audio-clips` resets only the corresponding Clip properties and never applies the same effect twice (e.g., reset `source_offset: 0`, `source_end: null`, `gain: 1` when bounds and gain were baked).
