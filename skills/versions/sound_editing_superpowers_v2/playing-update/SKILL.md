---
name: playing-update
description: Use when calling playing_update (main agent only) for atomic Clip source-and-property updates.
---

# playing_update

Atomically update an existing AudioClip's `source_id` and/or playback properties (main agent only).

## Usage rules

- Use `playing_update` for an atomic source-and-properties change (e.g., adopting a DSP-baked or edited asset while resetting baked properties).
- **Avoid double-applying DSP-baked effects**: if S2 came from S1 with bounds `2..6` and `gain: 2` baked via `dsp_apply`, update with `{"clip_id":"C1","properties":{"source_id":"S2","source_offset":0,"source_end":null,"gain":1}}`, retaining position and any unbaked effects.
- **Gain is linear**: a relative dB adjustment multiplies the current gain by `10 ** (dB / 20)` (do not add dB directly to gain).
- `playback_rate` and `pitch_semitones` are independent. Duration is `(effective_end - source_offset) / playback_rate`. Reset an end trim with `source_end: null`.
- Within a Clip, Playlist time `t` maps to source time `source_offset + (t - position) * playback_rate`.
