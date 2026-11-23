---
name: omni-measure
description: Use when calling omni_measure to check duration, peak, RMS, or sample-aligned gain comparison.
---

# omni_measure

Measure objective signal properties (duration, peak, RMS, or sample-aligned gain comparison) of a named AudioSample or render.

## Usage rules

- Use `omni_measure` for duration, peak, RMS, or sample-aligned gain comparison. It does **not** identify sound events or assess perceptual quality.
- Read numeric measurements directly; model prose can misstate units.
- Do not turn `omni_measure` into dozens of tiny-window queries to reconstruct an event detector. A numerical peak alone does not identify a requested sound event.
