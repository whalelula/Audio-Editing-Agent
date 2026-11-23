---
name: generation-yue2
description: Use when calling YuE2-generate-tool for songs, sung lyrics, symbolic-planned music composition, or instrumental music generation.
---

# YuE2-generate-tool

Generate 48 kHz stereo songs or instrumental music via YuE2 (`YuE2-3B` + `YuE2-Vae`) as a new immutable AudioSample, with internal DeepSeek Prompt Enhancement.

## Usage rules

- **Prompt inputs**: Always supply a clear `instruction` describing genre, vocal character, language, instrumentation, mood, tempo/BPM, and lyrics or instrumental intent.
  - Supply explicit `lyrics` (with section tags like `[Verse]`, `[Chorus]`, `[Bridge]`) when specific words are required; PE preserves them verbatim unless `instruction` asks to write or change them.
  - Set `instrumental=true` (and omit vocal lyrics) for instrumental music; PE prepares `[Instrumental]` and instrumental tags.
- **Symbolic CoT (`cot`)**:
  - `full` (default): plans a melody-and-chord ABC score before rendering audio; best when musical structure and harmony should be inspectable/editable.
  - `melody`: plans melody only without chord symbols, allowing freer accompaniment.
  - `off`: generates audio directly without an ABC plan.
- **Optional `abc` conditioning**: You may supply a native YuE2 ABC score (`V: Vocal` and `V: Ins` monophonic voices, `M:`, `L:`, `Q:`, `K:`, `% section` comments, native chord symbols `major`, `m`, `dim`, `aug`, `7`, `maj7`, `m7`, `dim7`, `m7b5`, `sus4`, `sus2`, `6`, `m6`, `7sus4`, `m(maj7)`). Supplying `abc` requires `cot` to be `full` or `melody` (never `off`) and avoids non-native constructs (`w:` lyric lines, tuplets, repeat signs).
- Do not use YuE2 for spoken speech TTS or non-musical sound effects.

## Output and verification

- Returns `sample_id`, `duration`, and `abc` / `score_timing` when `cot` is `full` or `melody`. Does not change Playlist playback; adopt via `arranging-audio-clips` when ready.
- Symbolic planning and lyric inputs guide generation without guaranteeing sample-exact timing or exact word/note adherence. Verify sung lyrics and musicality with `omni-listen` / `omni-review` (spoken ASR alone can miss singing), and check endings/duration/artifacts.
