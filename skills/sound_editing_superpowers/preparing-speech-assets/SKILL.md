---
name: preparing-speech-assets
description: Use when speech editing, synthesis, source separation or deterministic processing must create a new reusable AudioSample.
---

# Prepare speech assets

Inputs are the current plan, source/reference IDs, evidence and preservation criteria. Return candidate IDs, their source and operation, output meanings, relevant metadata, and verification still needed. Asset creation does not change playback or finish a larger editing request.

Before the first asset-producing call, record its purpose and checks with `todo_write` if the plan is not recorded yet. This includes an exploratory SAM separation to identify a faint source: it is a planned diagnostic operation even though the original file and Playlist remain unchanged. Do not postpone planning until adopting its output.

## Select the operation

| Need | Route |
|---|---|
| Change clean speech words, expression or a supported defect | AuK-edit directly. |
| Edit speech in a mixture while preserving other sounds | SAM when isolation is needed; edit the target and retain the appropriate residual. |
| Keep or remove a described sound | SAM target or residual respectively; no automatic AuK pass. |
| Speak specified text | AuK-generate, using a voice reference only when needed. |
| Bake bounds, gain, speed or pitch for reuse/model input | `dsp_apply` on the named source asset with explicit parameters. |

Use the current tool schema for available modes and parameters. Model names are not guarantees of capability. Do not install models, start services or invent unavailable EQ, alignment, fades or effects. A service error is a processing limitation to diagnose, not permission to switch to an unrelated capability.

For word edits, identify original and replacement text plus enough context to distinguish repeated words. For insertion/deletion, give before/after text anchors. Supply audible source descriptions from observations, not filenames or benchmark labels. Prompt enhancement and required internal transcription do not replace the parent agent's task analysis or output verification.

For TTS, supply the complete words to speak and requested voice/delivery. Reference words describe the example recording, not the target text. Preserve numbers, names and intended pronunciation; ASR spelling or punctuation differences alone need not mean the audio says the wrong words. Carry useful phrase context into generation and assess transitions; do not invent unsupported context or timing parameters.

AuK regenerates its supplied asset: unchanged wording, voice, background and timing are not locked. Prefer editing the pre-edit source again when that avoids accumulated changes. SAM target/residual need not sum exactly to the input; target score does not assess the residual, and outputs may have a different channel format. Verify retained outputs according to the plan before adopting them.

DSP reads the AudioSample, not the Clip's current settings. Its source bounds are in original-source seconds; speed changes duration independently of pitch. Record baked parameters so `arranging-audio-clips` can reset only the corresponding Clip properties. Keep original and candidate assets; use `reviewing-speech` for the proposed candidate, and `correcting-sound-edits` for evidence-backed revisions.
