---
name: mixing-render
description: Use when calling mixing_render (main agent only) to render the current Playlist to an output audio asset.
---

# mixing_render

Render the current Playlist into a deliverable output audio asset (main agent only).

## Usage rules

- `mixing_render` adds **no normalization or limiter**. Always check output duration, peak, and `over_full_scale` on the returned result.
- Do not hide over-range samples or silently change a requested exact gain; if clipping avoidance is a hard criterion, resolve the conflict or stop (`workflow-stop`).
- Required before `workflow-finish` whenever playback has changed. If playback changes after a render or review, refresh affected evidence and re-render before finishing.
- When arrangement changes audible balance, overlap, or timing, run `reviewing-audio` (`omni-review` / `omni-listen`) on the rendered result itself.
