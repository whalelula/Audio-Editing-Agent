---
name: planning-sound-edits
description: Use before changing audio or playback, or when new evidence changes an existing editing approach, preservation requirement or verification strategy.
---

# Plan an editable sound project

Use the request and analysis to choose the smallest supported change. A plan guides decisions; it does not freeze tool order. Resolve essential uncertainties before dependent edits. When resolving an uncertainty requires a model or DSP call, record a provisional plan before creating its diagnostic asset: name the question, protected content and evidence needed to adopt or reject the result. Pure listening, transcription and metadata inspection can precede this plan.

## Record the decision

Use `todo_write` with steps sized to the task. Include these facts in the step descriptions or accompanying concise reasoning:

- Target assets/clips and the desired result.
- Hard requirements: explicit words, selected speaker/source, numeric controls and protected content that must hold.
- Soft objectives: subjective improvements and permitted tradeoffs. A subjective requirement explicitly made mandatory by the user remains mandatory.
- Current evidence and justified assumptions; missing information that must be established.
- Whether new assets are needed, how selected results will enter playback, and how the requested result and preservation will be checked.

Keep at most one main step in progress. Replace remaining steps when results change the approach; do not mark an attempted or failed operation completed. Reuse current-turn findings instead of restarting analysis mechanically.

## Choose the scope of work

Playback-only gain/rate/pitch/bounds/position normally goes directly to `arranging-audio-clips`. A processed asset needed for reuse or another model goes through DSP in `preparing-speech-assets`. Model edits and generation also prepare assets; source separation is justified by source selection or protection needs, not a mandatory first pass. Return to preparation if an arrangement or review exposes a new problem.

Start with one candidate. Generate alternatives when evidence identifies a defect, a useful comparison or distinct plausible approaches worth testing. Complexity, remaining budget and expected benefit determine whether to delegate independent questions. Reserve capacity for verification and explicit completion; using the entire budget on generation can leave an unverifiable result.

Example: “Hard: replace only ‘cold’ with ‘hot’, preserve other words and the voice. Soft: natural delivery. Establish original text → edit the speech asset → verify words and preservation → adopt and export.” These are this task's dependencies, not a universal pipeline.

When criteria cannot be met with the available tools, record the concrete limitation. Use `correcting-sound-edits` to assess alternatives and `finishing-sound-editing` to report the outcome; do not weaken failed hard criteria to close the plan.
