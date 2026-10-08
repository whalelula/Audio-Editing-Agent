---
name: analyzing-audio
description: Use when an audio request needs interpretation, source identification, words or lyrics, musical or sound-event facts, input roles or clarification from evidence.
---

# Analyze the audio task

Produce a concise working brief: **target asset/clip; requested change; protected content; evidence IDs and findings; assumptions; unresolved essential facts**. Supplied project facts are already known. `playing_inspect` reads metadata and playback state, not audible content.

## Choose evidence for the question

| Question | Evidence needed |
|---|---|
| Exact gain, rate, pitch, trim or placement | Clip scope, current properties and source bounds; no automatic listening or ASR. |
| Words, lyrics, voice or delivery | Load working-with-speech for spoken speech or working-with-music for singing; establish target text and protected qualities. |
| Environmental sound, event or material | Load working-with-sound-effects; identify audible source, occurrence, temporal scope and protected surroundings. |
| Musical style, instrument, structure or timing | Load working-with-music; distinguish described style from exact tempo, pitch, note or beat requirements. |
| Edit one source in a mixture | Identify target and protected sources separately; load relevant modality methods, assess overlap and whether isolation is needed. |
| Generate without input | Establish requested content, duration, style and prohibited content; no fake silent source or invented input observations. |
| Transfer content between recordings | Map each input ID to its role: destination, donor, voice/style reference or protected original. Inspect each only as needed; a reference asset is not automatically playing. |

Ask `omni_listen` a focused question about the named asset or render. Use `omni_transcribe` when spoken words matter; singing needs explicit lyric evidence, not a presumed spoken transcript. A caption is not a transcript, and ASR is not reliable word-level timing. Do not infer word, speaker, event or beat boundaries from transcript order, a filename or approximate listening windows. Available tools may regenerate a whole asset without guaranteeing unchanged samples elsewhere.

Ask for observable facts before deciding whether a task succeeded. Do not embed expected counts, known deletions, a predicted pitch shift or the editor's conclusion into model questions. Neutral A/B questions should name the same properties for each input; use `omni_compare` for separate Qwen observations. It returns independent records, not a combined verdict. MOSS native A/B observations are a different source of evidence and may disagree with Qwen or themselves.

When enabled, `omni_music_transcribe` estimates notes/instrument groups and registers immutable MIDI only after a complete generation. `omni_music_analyze` provides MOSS musical observations. Each model input, including reference B, must contain at most 30 seconds: explicitly choose a range for longer audio. Partial generation or incomplete coverage cannot establish absence in unseen audio. An empty transcription can be a model miss, not proof of silence.

Use optional `start_seconds`/`end_seconds` to observe a local interval without creating an edited asset. Returned `observed` bounds and windows use the original object's timeline; reference bounds are independent. Local transcripts do not replace the whole-asset transcript. Use `omni_measure` for duration, peak, RMS or a sample-aligned gain comparison; it does not identify events or assess quality. If `omni_beats` is available, use its estimated beats/downbeats for musical timing, checking ambiguous boundaries by listening. Its positions are model estimates, not exact musical ground truth.

Use `dsp_transients` for independent energy and spectral candidate estimates, and `dsp_envelope` for RMS envelope, time to peak and bounded/censored decay. A MIDI note count is an estimated transcription count; a transient count is a detector's candidate count. Neither is a verified number of acoustic events. Compare methods where a count matters, keep contradictory estimates visible, and use focused listening to assess what candidates represent. Multiple returned counts are not votes to average into an exact truth.

Do not turn region measurement into dozens of tiny-window queries to reconstruct an event detector. A numerical peak alone does not identify the requested sound. Prefer an existing suitable timing model or a focused interval check; if required precision remains unsupported, report that limitation instead of exhausting the budget on a finer scan.

For subjective requests such as “more natural,” “jazzy” or “a bit slower,” state a restrained task-specific interpretation and preserve unrelated qualities. Do not invent extra cleanup or creative changes. A later request to slow down is relative to the accepted previous playback unless stated otherwise. If an essential target or required precision cannot be established after useful supported analysis, give that limitation to finishing-sound-editing for an explicit stop.

Reuse evidence only for its exact object, actual covered interval and question. A local observation cannot certify unseen audio. Original word facts may survive a Clip gain change; old balance judgments do not describe the changed playback. If the supporting observation is missing from context, re-establish it.

The turn baseline represents previously accepted playback. Use it as a comparison, not as permission to flatten and replace editable clips. Reference audio is a library asset until explicitly placed. Return the working brief to `planning-sound-edits`; return here when later evidence changes the task understanding.
