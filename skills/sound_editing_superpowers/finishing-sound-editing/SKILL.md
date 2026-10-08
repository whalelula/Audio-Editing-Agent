---
name: finishing-sound-editing
description: Use when the main audio task is ready for delivery, needs an explicit no-change result, or must stop because requirements cannot be met or verified.
---

# Finish the actual request

This skill's workflow calls belong to the main agent. A delegated worker returns its bounded findings to the parent instead.

Check the current request and plan: hard requirements supported by evidence, intended scope complete, relevant preservation checked, soft limitations accurately described. Intermediate preparation does not finish a larger editing request. Budget, elapsed effort, a successful tool or a favorable model description alone does not establish completion.

## Choose the truthful outcome

| Actual result | Completion |
|---|---|
| Playback modified and requirements met | `mixing_render`, check the current result, then `workflow_finish` with that render_id and a concise summary. |
| Explicitly requested standalone processed/generated asset, Playlist unchanged | Finish without render_id; identify the validated sample IDs and limitations. |
| Analysis or justified no-op, Playlist unchanged | Finish without render_id; state findings or why no change was appropriate. |
| Hard requirement failed, essential evidence missing or requested precision unsupported | `workflow_stop` with the concrete unmet condition. |

Check output duration, peak and over_full_scale. Render adds no normalization or limiting; do not hide over-range samples or silently change a requested exact gain. If clipping avoidance is a hard criterion, resolve that conflict or stop. Soft limitations must not be presented as a fully achieved improvement.

Provide optional `evidence_ids` containing registered observation IDs that support the summary. Preserve identity, actual coverage, method/model provenance and any partial generation or disagreement in the conclusion. Distinguish measurements, estimates and inferences, preserving their uncertainty in the final response. Cache reuse supplies the same evidence, not a fresh corroboration. `workflow_finish` validates references and current render identity; it does not judge quality, infer missing checks or generate audio.

When arrangement affects balance or timing, use reviewing-audio on the final audio. If playback changes after review/export, refresh the affected evidence and render before finishing. A stale render or unchanged original Playlist cannot stand in for a newly created asset. Workflow tools do not render or review for you.

Summarize what changed, what was checked, the delivered render or asset IDs, and any material limitation. Do not claim to have heard or verified something without matching evidence. Complete the plan according to the actual outcome; ending with prose alone leaves the task incomplete.

Stopped, incomplete, failed and interrupted turns restore previous playback while keeping candidate assets. Successful turns retain their arrangement; the next turn has a fresh task and budget. Use historical evidence only for its original objects and questions.
