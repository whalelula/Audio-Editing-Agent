---
name: playing-replace
description: Use when calling playing_replace (main agent only) to swap a Clip's source while keeping all existing Clip properties.
---

# playing_replace

Replace an AudioClip's `source_id` while preserving all existing Clip properties (main agent only).

## Usage rules

- `playing_replace` preserves all existing Clip properties (`source_offset`, `source_end`, `gain`, `playback_rate`, `pitch_semitones`, `position`) and **rejects invalid bounds** on any replacement.
- Use `playing_replace` **only** when the existing properties fit every new source. If bounds, gain, speed, or pitch were baked into the new asset (or need changing), use `playing-update` instead.
- When replacing an existing playing Clip with separated/edited parts, replace the original Clip rather than adding over it.
