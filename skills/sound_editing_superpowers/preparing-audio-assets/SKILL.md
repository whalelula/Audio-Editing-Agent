---
name: preparing-audio-assets
description: Use when generation, editing, source separation or deterministic processing must create a new reusable AudioSample for any audio modality.
---

# Prepare audio assets

Inputs are the current plan, source/reference IDs, evidence and preservation criteria. Return candidate IDs, their source and operation, output meanings, relevant metadata, and verification still needed. Asset creation does not change playback or finish a larger editing request.

Before the first asset-producing call, record its purpose and checks with `todo_write` if the plan is not recorded yet. This includes an exploratory SAM separation to identify a faint source: it is a planned diagnostic operation even though the original file and Playlist remain unchanged. Do not postpone planning until adopting its output.

## Prepare the selected operation

| Need | Route |
|---|---|
| Choose a generation, editing or separation operation | Use selecting-audio-models and the relevant working-with-speech, working-with-sound-effects or working-with-music method. |
| Edit one part of a mixture while protecting the rest | Isolate when needed; edit the target and retain verified unaffected parts. |
| Keep or remove a described source | SAM target or residual respectively; no automatic regeneration pass. |
| Add content while preserving existing audio | Prefer an independently generated layer when the request permits; original playback remains separately editable. |
| Bake bounds, gain, speed or pitch for reuse/model input | `dsp_apply` on the named source asset with explicit parameters. |

Use the current tool schema for available modes and parameters. Model names are not guarantees of capability. Do not install models, start services or invent unavailable EQ, alignment, fades or effects. A service error is a processing limitation to diagnose, not permission to switch to an unrelated capability.

Supply factual source descriptions from observations, not filenames or benchmark labels. A desired result is not a description of the original. Voice/style references, source audio and target text/lyrics have distinct roles. Prompt enhancement and internal transcription do not replace parent analysis or output verification.

Read the actual result's scope before arranging it: a whole replacement, a new stem, a local output containing original audio outside its region, and a target/residual pair require different adoption. Inspect musical output_scope and source_offset_in_output when returned. Never assume a returned asset is only the requested patch.

Regeneration does not lock other words, voices, instruments, timing or background. Prefer the pre-edit source again when that avoids accumulated damage. SAM target/residual need not sum exactly to the input; target score does not assess the residual, and output channel formats may differ. Verify every retained output before adopting it. Extracting a target alone is insufficient when the rest must also survive.

DSP reads the AudioSample, not the Clip's current settings. Bounds are in source seconds; speed changes duration independently of pitch. Record baked parameters so arranging-audio-clips resets only the corresponding Clip properties. Keep original and candidate assets; use reviewing-audio for the candidate and correcting-sound-edits for evidence-backed revisions.
