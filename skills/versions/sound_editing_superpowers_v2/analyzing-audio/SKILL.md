---
name: analyzing-audio
description: Use when an audio request needs interpretation, source identification, words or lyrics, musical or sound-event facts, input roles or clarification from evidence.
---

# Analyze the audio task

Produce a concise working brief: **target asset/clip; requested change; protected content; evidence IDs and findings; assumptions; unresolved essential facts**. Supplied project facts are already known. Load `run-python` (`project.snapshot()`) when reading clip metadata and playback state (not audible content).

## Choose evidence for the question

| Question | Evidence needed |
|---|---|
| Exact gain, rate, pitch, trim or placement | Clip scope, current properties and source bounds (`run-python` (`project.snapshot()`)); no automatic listening or ASR. |
| Words, lyrics, voice or delivery | Load `working-with-speech` for spoken speech (`moss-transcribe`, `omni-listen`) or `working-with-music` for singing; establish target text and protected qualities. |
| Environmental sound, event or material | Load `working-with-sound-effects`; identify audible source, occurrence, temporal scope and protected surroundings (`omni-listen`). |
| Musical style, instrument, structure or timing | Load `working-with-music`; distinguish described style from exact tempo, pitch, note or beat requirements (`omni-listen`, `omni-beats`). |
| Edit one source in a mixture | Identify target and protected sources separately; load relevant modality methods, assess overlap and whether isolation is needed. |
| Generate without input | Establish requested content, duration, style and prohibited content; no fake silent source or invented input observations. |
| Transfer content between recordings | Map each input ID to its role: destination, donor, voice/style reference or protected original. Inspect each only as needed; a reference asset is not automatically playing. |

Load the relevant omni-lens tool skill (`omni-listen`, `moss-transcribe`, `run-python`, `omni-beats`) for its usage rules and limitations. Never infer word, speaker, event or beat boundaries from transcript order, a filename or approximate listening windows.

For subjective requests such as “more natural,” “jazzy” or “a bit slower,” state a restrained task-specific interpretation and preserve unrelated qualities. Do not invent extra cleanup or creative changes. A later request to slow down is relative to the accepted previous playback unless stated otherwise. If an essential target or required precision cannot be established after useful supported analysis, give that limitation to `finishing-sound-editing` for an explicit stop.

Reuse evidence only for its exact object, actual covered interval and question. A local observation cannot certify unseen audio. Original word facts may survive a Clip gain change; old balance judgments do not describe the changed playback. If the supporting observation is missing from context, re-establish it.

`original_sample_id` identifies the imported original source; `reference_sample_id` identifies a target reference. Both remain library assets until explicitly placed. New sessions start with an empty Playlist; later turns retain accepted playback. Inspect the current arrangement and its source assets as needed; no comparison asset is automatically created for a turn. Preserve editable clips when comparing playback. Return the working brief to `planning-sound-edits`; return here when later evidence changes the task understanding.
