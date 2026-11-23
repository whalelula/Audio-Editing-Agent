---
name: omni-review
description: Use when calling omni_review to evaluate a candidate AudioSample or final render against explicit criteria and references.
---

# omni_review

Evaluate an audio candidate or render with focused questions, explicit criteria, and appropriate reference IDs.

## Usage rules

- Supply focused questions, explicit hard/soft criteria, and suitable asset/render references.
- Its verdict is **evidence to interpret**, not an automatic completion command. Keep instruction compliance distinct from sound quality.
- For transferred content, destination and donor support different checks; one comparison cannot silently stand in for both.
- For later turns, compare relative changes against the accepted prior playback, not only the original recording.
- For an uncertain verdict, identify what is unknown and seek independent evidence. Repeatedly judging unchanged audio until one verdict passes supplies no improvement; a service error does not prove the audio is bad.
