---
name: generation-stable-audio
description: Use when calling StableAudio-generate-tool for sound effects, ambience, or shorter audio generation.
---

# StableAudio-generate-tool

Generate environmental sounds, sound effects, ambience, or shorter audio (supports durations under 10 seconds, up to 380 seconds) as a new immutable AudioSample. Stable Audio does not control exact lyrics.

## Usage rules

- Specify the audible source, material/texture, requested duration, and prohibited content. Avoid accidental speech or music when excluded by the request.
- Prefer generating an independent layer when adding a background or sound event to an existing recording, so the original playback remains separately editable.
- Do not treat musical FX stems as general environmental-sound generation, and do not silently change duration to fit a model preference.

## Output and verification

- Generation does not change Playlist playback; adopt via `arranging-audio-clips` when ready.
- Verify source/material identity, event count/order, duration, unwanted sources, and artifacts with `omni-listen` / `omni-review` and `omni-measure`.
- When adding layers, review the final render for audibility, balance, and clipping.
