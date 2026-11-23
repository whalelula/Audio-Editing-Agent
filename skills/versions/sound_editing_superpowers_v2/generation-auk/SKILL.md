---
name: generation-auk
description: Use when calling AuK-generate-tool for spoken speech generation or TTS.
---

# AuK-generate-tool

Generate spoken speech (TTS) as a new immutable AudioSample. Current AuK tools handle spoken speech only, not sung lyrics.

## Usage rules

- Provide the complete target text and intended delivery (voice, accent, emotion, emphasis). Preserve names, numbers, and intended pronunciation.
- A voice reference supplies voice evidence only, not the words to generate. Reference assets stay silent in the library until explicitly placed.
- Use supported parameters rather than inventing unsupported context fields.
- If a voice reference or input requires pre-trimming or normalization, process it first with `dsp-apply` and record any baked parameters.

## Output and verification

- Generation does not change Playlist playback; adopt via `arranging-audio-clips` when ready.
- Verify output with `omni-transcribe` (compare complete wording; valid written variants of the same spoken numbers or punctuation alone are not errors) and `omni-listen` / `omni-review` (voice, expression, intelligibility, artifacts).
- Input prompts or internal transcription never verify output.
