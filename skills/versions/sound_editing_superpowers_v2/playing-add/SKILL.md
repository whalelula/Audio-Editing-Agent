---
name: playing-add
description: Use when calling playing_add (main agent only) to place an AudioSample as a new AudioClip on the Playlist.
---

# playing_add

Place an AudioSample onto the Playlist as a new AudioClip (main agent only).

## Usage rules

- New sessions start with an empty Playlist; `original_sample_id` and `reference_sample_id` are library assets with no Clip until explicitly placed.
- The **first placed asset** sets the output sample rate and channel count; no input duration is reserved as silence.
- `position` is Playlist time and cannot be negative (`>= 0`). Overlaps sum, gaps are silent; there are no tracks, automatic ripple, splitting, envelopes, or fades.
- `source_offset` and `source_end` are in original-source time (`0 <= source_offset < effective_end <= source.duration`; `null` means source end).
- Before adding a layer over an existing Clip, inspect the model's `output_scope`: do not add a whole edited result, SAM part, or ACE local lego over an already-playing original Clip if that doubles content.
