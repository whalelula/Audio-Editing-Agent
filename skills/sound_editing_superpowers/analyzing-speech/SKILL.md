---
name: analyzing-speech
description: Use when a speech request needs interpretation, audible facts, exact words, target identification or clarification from audio evidence.
---

# Analyze the speech task

Produce a concise working brief: **target asset/clip; requested change; protected content; evidence IDs and findings; assumptions; unresolved essential facts**. Supplied project facts are already known. `playing_inspect` reads metadata and playback state, not audible content.

## Choose evidence for the question

| Question | Evidence needed |
|---|---|
| Exact gain, rate, pitch, trim or placement | Clip scope, current properties and source bounds; no automatic listening or ASR. |
| Replace, insert or delete words | Original transcription, complete intended wording and an unambiguous occurrence/context. |
| Voice, emotion, delivery or repair | Targeted listening for the current quality and desired difference; transcription when words must remain unchanged. |
| Edit one speaker or background source | Audible distinguishing description, protected sources and overlap; decide whether isolation is necessary. |
| Generate speech | Complete target text and requested delivery; listen to a supplied voice reference only when it informs voice matching. |

Ask `omni_listen` a focused question about the named asset or render. Use `omni_transcribe` when words matter. A caption is not a transcript, and ASR is not reliable word-level timing. Do not infer precise edit boundaries from approximate listening windows or transcript order. Available tools may regenerate a whole asset without guaranteeing unchanged samples elsewhere.

For subjective requests such as “more natural,” identify a relevant audible property, state a restrained interpretation and preserve unrelated qualities. Do not add general denoising, enhancement, text rewriting or voice redesign. If the intended speaker or occurrence cannot be distinguished after useful focused analysis, give that limitation to `finishing-sound-editing` for an explicit stop.

Reuse evidence only when it refers to the same immutable asset or exact render, covers the relevant audio and answers the current question without unresolved material uncertainty. Original word facts may survive a Clip gain change; old balance judgments do not describe the changed playback. If the supporting observation is missing from context, re-establish it.

The turn baseline represents previously accepted playback. Use it as a comparison, not as permission to flatten and replace editable clips. Reference audio is a library asset until explicitly placed. Return the working brief to `planning-sound-edits`; return here when later evidence changes the task understanding.
