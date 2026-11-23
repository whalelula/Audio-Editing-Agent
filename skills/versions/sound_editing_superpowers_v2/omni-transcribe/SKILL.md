---
name: omni-transcribe
description: Use when calling omni_transcribe to transcribe spoken words in an AudioSample or render.
---

# omni_transcribe

Transcribe spoken words in a named AudioSample or render.

## Usage rules

- Use `omni_transcribe` when spoken words matter. Singing needs explicit lyric evidence via `omni-listen` / `omni-review`, not a presumed spoken transcript (a spoken transcript may omit singing).
- A caption is not a transcript, and ASR is **not** reliable word-level timing: do not infer word, speaker, event, or beat boundaries from transcript order or crop/delete by guessed times.
- Local transcripts (`start_seconds` / `end_seconds`) do not replace a whole-asset transcript.
- When comparing edited/generated speech against target text, valid written variants of the same spoken numbers or punctuation alone are not audible errors; missing or changed words need investigation. Input transcription never verifies output.
