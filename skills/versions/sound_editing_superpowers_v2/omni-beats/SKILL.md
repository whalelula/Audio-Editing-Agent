---
name: omni-beats
description: Use when calling omni_beats to estimate musical beats and downbeats on an AudioSample's timeline.
---

# omni_beats

Estimate musical beats and downbeats using BeatThis on the named AudioSample's source timeline.

## Usage rules

- Returned positions are **model estimates**, not exact musical ground truth.
- Check relevant or ambiguous boundaries (especially short clips, pickups, or ambiguous meter) with a focused local `omni-listen`.
- Before placing beat-synchronized hits on the Playlist, map verified source positions through each Clip's `source_offset`, `position`, and `playback_rate`: `playlist_time = position + (source_time - source_offset) / playback_rate`.
