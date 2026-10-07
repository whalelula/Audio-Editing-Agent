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

For subjective requests such as “more natural,” “jazzy” or “a bit slower,” state a restrained task-specific interpretation and preserve unrelated qualities. Do not invent extra cleanup or creative changes. A later request to slow down is relative to the accepted previous playback unless stated otherwise. If an essential target or required precision cannot be established after useful supported analysis, give that limitation to finishing-sound-editing for an explicit stop.

Reuse evidence only for its exact object, actual covered interval and question. A local observation cannot certify unseen audio. Original word facts may survive a Clip gain change; old balance judgments do not describe the changed playback. If the supporting observation is missing from context, re-establish it.

The turn baseline represents previously accepted playback. Use it as a comparison, not as permission to flatten and replace editable clips. Reference audio is a library asset until explicitly placed. Return the working brief to `planning-sound-edits`; return here when later evidence changes the task understanding.
