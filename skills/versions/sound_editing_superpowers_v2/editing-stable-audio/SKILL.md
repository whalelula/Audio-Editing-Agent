---
name: editing-stable-audio
description: Use when calling StableAudio-edit-tool for timbre/material transformation, multi-interval inpainting, or tail continuation.
---

# StableAudio-edit-tool

Edit an existing AudioSample via Stable Audio, returning a new immutable AudioSample (supports up to 380 seconds; does not control exact lyrics).

## Usage rules

- **Transformation strength**: larger transformation strength **increases** change (opposite of ACE cover strength). Never transfer numeric strength settings across models without checking meaning.
- **Inpainting**: supports multiple inpaint intervals using evidence-based source-time bounds.
- **Continuation**: tail continuation only; `target_duration` is the **final total length** (including the original portion), not the number of added seconds.
- **Whole-source timbre/material changes**: justify strength and verify that requested event patterns and temporal structure survive.

## Output and verification

- Continuation returns an asset containing both the original portion and the continuation; inspect output bounds before arranging.
- Verify target change, preserved rhythm/events, transitions, unwanted sources, and artifacts against the original.
