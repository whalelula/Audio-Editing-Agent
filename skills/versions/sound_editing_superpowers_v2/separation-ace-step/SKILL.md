---
name: separation-ace-step
description: Use when calling ACEStep-separate-tool to extract a specific musical stem or part without needing a residual.
---

# ACEStep-separate-tool

Extract a requested musical part/stem from an existing AudioSample, returning only that extracted AudioSample (no residual). Separation never changes Playlist playback.

## Usage rules

- Choose `ACEStep-separate-tool` only when the extracted musical part alone suffices.
- If the request requires retaining, editing, or inspecting the residual (everything else), use `separation-sam` instead.

## Output and verification

- Verify the extracted stem for musical identity, bleed/artifacts, and completeness before adopting it into the Playlist.
