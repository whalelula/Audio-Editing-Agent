---
name: moss-transcribe
description: Use when transcribing spoken words with speaker labels and timestamps via moss_transcribe (MOSS-Transcribe-Diarize).
---

# Formal Speech Transcription (`moss_transcribe`)

Use `moss_transcribe(sample_id=...)` or `moss_transcribe(render_id=...)` to obtain speaker-attributed segments (`speaker`, `start_seconds`, `end_seconds`, `text`) relative to the start of the selected audio. Reuse or verify these segments before calling `AuK-edit-tool` or `AuK-generate-tool` with a voice reference.
