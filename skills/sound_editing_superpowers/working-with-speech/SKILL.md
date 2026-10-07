---
name: working-with-speech
description: Use when spoken words, speaker identity, voice, expression, speech repair or TTS are targets or protected content in an audio request.
---

# Work with spoken speech

Apply this method with analyzing-audio, preparing-audio-assets and reviewing-audio as needed. Singing belongs to working-with-music; the current AuK tools do not edit sung lyrics.

## Establish and prepare

- For content edits, transcribe the source, identify original/replacement words and disambiguate repeated occurrences. Insertions/deletions need before/after text anchors. Preserve all other words unless requested otherwise.
- For voice, accent, emotion, emphasis or repair, listen for the actual property and distinguish the desired change from protected text and speaker qualities. “Emphasize cold” requires an audible emphasis change, not merely the same transcription.
- For TTS, give complete target text and delivery. A voice reference supplies voice evidence, not the words to generate. Preserve names, numbers and intended pronunciation; use supported controls rather than invented context parameters.
- For multiple speakers, identify which occurrences belong to which voice and what is protected. A whole mixed-speech regeneration does not guarantee every speaker survives. Isolate or use reliably bounded material when needed; stop if an essential speaker/occurrence cannot be established.
- Mixed backgrounds may justify separation and retaining a residual. Clean speech can be edited directly. Regenerating the whole asset is not a sample-preserving word splice, even when the request names one word.

Use selecting-audio-models for the route. AuK handles supported spoken content, delivery and repairs; Playing handles exact speed, gain and pitch. A processed model input may require DSP, with baked effects recorded explicitly.

## Verify the requested difference

Transcribe edited/generated speech and compare the intended complete wording, including protected words. Valid written forms of the same spoken numbers or punctuation alone are not errors. Listen/review for relevant voice, expression, intelligibility, artifacts and preserved background. Input transcription never verifies output.

When speech is recombined with other sources, inspect the final render for balance, duplicate speech and clipping. If new timing changes overlap, candidate review alone is insufficient. ASR does not provide precise word boundaries; do not crop or delete by guessed times.

For a later turn, keep accepted source assets and playback settings unless the request changes them. A speed adjustment after denoising normally updates the existing Clip rather than generating speech again. Use correcting-sound-edits for a demonstrated defect; unchanged wording cannot certify successful denoising or emphasis.
