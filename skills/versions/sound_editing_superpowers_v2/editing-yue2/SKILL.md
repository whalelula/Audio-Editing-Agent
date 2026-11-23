---
name: editing-yue2
description: Use when calling YuE2-edit-tool for score-conditioned music covers, style/genre rearrangements, reharmonization, lyric adaptation, or vocal-to-instrumental edits on an existing AudioSample.
---

# YuE2-edit-tool

Transform, cover, reharmonize, or adapt an existing music `sample_id` via score-conditioned YuE2 whole-song regeneration (48 kHz stereo), returning a new immutable AudioSample with internal DeepSeek Prompt Enhancement and automatic duration matching.

## Usage rules

- **Source conditioning (`abc` / `transcription_id`) and lyric transcription**:
  - YuE2 conditions on an ABC score rather than raw waveforms. You may first run `omni_music_transcribe_abc` (`omni-music-transcribe-abc`) to inspect/edit the ABC and pass `transcription_id` and/or edited `abc`, **or** omit both to let `YuE2-edit-tool` auto-transcribe `sample_id` with SheetSage2.
  - `YuE2-edit-tool` also runs `omni_transcribe` on `sample_id` to transcribe source lyrics and returns `transcription_lyrics` alongside `transcription_abc`.
  - When auto-transcribing, pass `source_description` (from `omni-listen`) if unrelated source characteristics (tempo, instrumentation feel, vocal register) must be preserved.
- **Choosing `cot`**:
  - `melody`: conditions on melody only (chord symbols omitted/stripped on auto-transcription), giving accompaniment and harmony freedom. Best for zero-shot style, genre, or instrumentation covers that preserve melody.
  - `full`: conditions on both melody and chord symbols. Best for chord reharmonization, chord-preserving arrangements, or lyric edits keeping the original harmonic structure.
- **Editing ABC scores directly**:
  - Preserve native headers (`M:`, `L:`, `Q:`, `V: Vocal`, `V: Ins`, `K:`), bar totals, and native chord vocabulary (`major`, `m`, `dim`, `aug`, `7`, `maj7`, `m7`, `dim7`, `m7b5`, `sus4`, `sus2`, `6`, `m6`, `7sus4`, `m(maj7)`).
  - For vocal-to-instrumental edits without vocals, set `instrumental=true` and consider moving `Vocal` melody notes into `Ins` (keeping `Vocal` rests/chords) when exact lead preservation is needed.
  - For lyric adaptation/translation, align phrasing and syllable counts with the `Vocal` melody rather than inserting `w:` fields into ABC.
- Whole-song regeneration does not guarantee identical waveform, singing timbre, or unedited passages outside changed bars, and is not sample-exact DSP or waveform inpainting.

## Output, automatic match-crop, and verification

- After generation, `YuE2-match-crop-tool` runs **automatically** against `sample_id` via CENS subsequence DTW when generated duration differs from `sample_id`.
- Inspect `matching` (`status`: `matched`, `not_needed`, `no_match`, or `error`) and `duration_preparation`. When `crop_applied=true`, `recorded['sample_id']` is the cropped asset and `recorded['generated_sample_id']` retains the raw generation.
- If matching failed or needs tighter/looser tolerances, load `dsp-yue2-match-crop` and re-run `YuE2-match-crop-tool` on `generated_sample_id`.
- Playback stays unchanged until a Playing tool places the asset. Verify edited music, lyrics, harmony, and boundaries via `omni-listen` / `omni-review` (and `omni_music_transcribe_abc` if symbolic comparison is needed) before adoption.
