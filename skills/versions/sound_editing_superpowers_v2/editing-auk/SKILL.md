---
name: editing-auk
description: Use when calling AuK-edit-tool for spoken word edits, voice/accent/emotion changes, emphasis, or speech repair.
---

# AuK-edit-tool

Edit spoken speech in an existing AudioSample, returning a new immutable AudioSample. Current AuK tools handle spoken speech only, not sung lyric editing.

## Usage rules

- For word/content edits: transcribe the source first (`omni-transcribe`), identify exact original and replacement words, and disambiguate repeated occurrences. Insertions and deletions require before/after text anchors. Preserve all other words unless requested otherwise.
- For voice, accent, emotion, emphasis, or repair: establish the audible property first (`omni-listen`) and distinguish the requested change from protected words and speaker identity.
- Mixed backgrounds or multiple speakers: regenerating a whole asset is not a sample-preserving word splice and does not guarantee every speaker or background survives. Isolate with `separation-sam` or bound the material first when protection is needed.
- If the source input requires pre-trimming or gain/speed/pitch baking, use `dsp-apply` first.

## Output and verification

- Whole-asset regeneration may alter words, voice, or background outside the target. Prefer the pre-edit source when iterating to avoid accumulated damage.
- Verify complete wording (`omni-transcribe`) and delivery/preservation (`omni-listen` / `omni-review`). Unchanged wording alone does not certify successful denoising or emphasis.
