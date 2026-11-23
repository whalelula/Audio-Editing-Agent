---
name: editing-ace-step
description: Use when calling ACEStep-edit-tool for music cover, flow edit, repaint, extension, complete, or lego stem editing.
---

# ACEStep-edit-tool

Edit music or songs in an existing AudioSample via ACE-Step, returning a new immutable AudioSample (up to 600 seconds). Note: the 10-second generation minimum does **not** apply to ACE editing modes.

## Mode semantics and adoption

- **Cover strength**: larger cover strength **increases source influence** (opposite of Stable Audio transformation strength).
- **Flow edit**: requires a factual source description from observations, not filenames or desired outcomes.
- **Repaint**: supports **one** interval; returns the whole result (not a patch-only stem). Use reliable source bounds and inspect transitions and outside preservation.
- **Extension** (before/after source): inspect `source_offset_in_output` when prepending, and decide Playlist placement from the request. Negative Clip positions are unsupported; do not silently shift protected content.
- **Complete**: fills requested musical parts; it does **not** extend timeline duration.
- **Full-length lego**: returns a new named stem; add as a layer only after assessing it alongside the protected source.
- **Local lego**: includes original audio outside the edited region; inspect `output_scope` and do **not** blindly sum the whole result over the original.

## Output and verification

- Editing may alter melody, singer identity, lyrics, accompaniment, or timing outside the target. Verify all protected musical qualities and transitions.
