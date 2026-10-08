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

Ask for observable properties without suggesting the answer. For A/B comparisons, ask the same factual question of each input; `omni_compare` provides separate observations. Keep the requested outcome separate from observations of the actual audio, and explain conclusions from the returned evidence.

When musical evidence is needed, load working-with-music for transcription and musical analysis. Choose a method that observes the property in question; use its tool description for input limits, output meanings and uncertainty. Interpret missing detections in light of the method's coverage and limitations.

Use optional `start_seconds`/`end_seconds` to observe a local interval without creating an edited asset. Returned `observed` bounds and windows use the original object's timeline; reference bounds are independent. Local transcripts do not replace the whole-asset transcript. Use `omni_measure` for duration, peak, RMS or a sample-aligned gain comparison; it does not identify events or assess quality. If `omni_beats` is available, use its estimated beats/downbeats for musical timing, checking ambiguous boundaries by listening. Its positions are model estimates, not exact musical ground truth.

Use `dsp_transients` for candidate timing and `dsp_envelope` for waveform shape when those properties help answer the question. Distinguish direct measurements, model estimates and inferences about audible content. Explain how each result supports the requested property; retain material uncertainty and conflicts between methods. Reusing a result does not add independent evidence.

Choose further analysis for the uncertainty it can resolve and the precision it supports. If available methods cannot establish a required fact, report that limitation and preserve enough budget for completion.

For subjective requests, state a restrained task-specific interpretation and preserve unrelated qualities. Do not invent extra cleanup or creative changes. Relative requests in later turns refer to accepted previous playback unless stated otherwise. If an essential target or required precision cannot be established after useful supported analysis, give that limitation to finishing-sound-editing for an explicit stop.

Reuse evidence only for its object, actual covered interval and question, and only if subsequent changes leave the observed property valid. A local observation cannot certify unseen audio. If the supporting observation is missing from context, re-establish it.

The turn baseline represents previously accepted playback. Use it as a comparison, not as permission to flatten and replace editable clips. Reference audio is a library asset until explicitly placed. Return the working brief to `planning-sound-edits`; return here when later evidence changes the task understanding.
