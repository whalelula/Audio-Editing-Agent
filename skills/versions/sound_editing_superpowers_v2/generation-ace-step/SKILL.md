---
name: generation-ace-step
description: Use when calling ACEStep-generate-tool for songs, sung lyrics, musical styles, instruments, or pure instrumental music.
---

# ACEStep-generate-tool

Generate songs or instrumental music as a new immutable AudioSample. Preferred project default for pure instrumental music when constraints are equally suitable.

## Usage rules

- Duration constraints: requires **at least 10 seconds**, up to **600 seconds**. Do not silently pad or extend duration merely to fit this minimum.
- Provide complete explicit lyrics unchanged in the lyrics field, clear vocal/instrumental intent, and any requested musical controls (singing language, BPM, key, meter).
- Passing BPM, key, meter, or lyric parameters is not proof that the generated audio satisfies them.
- Style references are distinct from source audio; do not infer singer-identity matching from a style reference.

## Output and verification

- Generation does not change Playlist playback; adopt via `arranging-audio-clips` when ready.
- Verify sung lyrics explicitly (do not rely on spoken ASR or instrumental labels), plus melody, instruments, duration, beginnings/endings, and artifacts.
- Exact tempo, key, or beat placement requires independent evidence beyond submitted parameters.
