---
name: omni-music-transcribe-abc
description: Use when calling omni_music_transcribe_abc (SheetSage2) to transcribe music audio into an editable native ABC lead sheet with Vocal/Ins melodies, chords, key, meter, and tempo.
---

# omni_music_transcribe_abc

Transcribe a music `sample_id` or `render_id` (whole asset or `start_seconds`/`end_seconds` interval) into a native ABC lead sheet and timing metadata using SheetSage2 (built on MERT-v2-FullSong).

## Usage rules

- Supply exactly one `sample_id` or `render_id`. Use `start_seconds` / `end_seconds` to scope a read-only interval in source seconds when transcribing an excerpt.
- **Mode selection (`melody_only`)**:
  - `melody_only=false` (default): outputs `Vocal` and `Ins` melodies plus key-aware quoted chord symbols; use for structural inspection, reharmonization, or `cot='full'` YuE2 editing.
  - `melody_only=true`: retains `Vocal` and `Ins` melodies while omitting chord symbols from ABC; use for flexible style covers with `YuE2-edit-tool` (`cot='melody'`).
- **Presets and limits**:
  - `preset='default'` uses 200s overlap / 100s lookahead sliding windows for long songs; `preset='paper'` uses 100s overlap / 0s lookahead.
  - `max_seconds` optionally caps audio duration from the start of the selected input.

## Interpreting outputs

- Returned `observation_id` (`transcription_id`), `abc`, chords, key, meter, and tempo are **model estimates**, not ground-truth notation.
- Check `completion_status` (`complete` vs `partial`), `warnings`, and `timing.first_measure_padding` / `timing.last_measure_padding` (exporter diagnostics record any leading or trailing rests inserted to align partial pickup/ending bars).
- When conditioning `YuE2-edit-tool`, pass the returned `transcription_id` (and any edited `abc`) so provenance stays bound to the source audio.
