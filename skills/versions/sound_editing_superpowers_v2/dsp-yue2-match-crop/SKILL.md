---
name: dsp-yue2-match-crop
description: Use when inspecting or re-running YuE2-match-crop-tool for CENS subsequence-DTW duration alignment on a YuE2-edit-tool output.
---

# YuE2-match-crop-tool

Align a `YuE2-edit-tool` output (`generated_sample_id`) to its bound original `sample_id` duration using CENS chroma + subsequence DTW, producing a new immutable cropped AudioSample at the original sample rate.

## Usage rules

- `YuE2-edit-tool` invokes this tool **automatically** whenever generated duration differs from `sample_id`. Call `YuE2-match-crop-tool` directly only to re-analyze a `YuE2-edit-tool` output with adjusted tolerances (`min_duration_ratio`, `max_duration_ratio`, `max_mean_cost`, `ambiguity_margin`).
- Accepts **only** direct `YuE2-edit-tool` outputs with bound source-audio provenance; never call on `YuE2-generate-tool`, other models, or arbitrary audio assets.
- `status='not_needed'` means frame counts already match at the generated sample rate.
- `status='no_match'` (for example, if the generation is shorter than the original or alignment cost exceeds `max_mean_cost`) creates no cropped asset: retain the uncropped `generated_sample_id` and evaluate/report the duration mismatch honestly rather than forcing an invalid trim.

## Adoption and verification

- `status='matched'` imports a new cropped `sample_id` and registers `duration_preparation` (`source_offset`, `source_end`). Playing and completion validate these prepared bounds.
- Low DTW cost is a pitch-class alignment heuristic, not perceptual acceptance. Listen to and compare the cropped sample (beginnings, endings, musical continuity) before placing it on the Playlist.
