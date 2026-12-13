---
name: finishing-sound-editing
description: Use when the main audio task is ready for delivery, needs an explicit no-change result, or must stop because requirements cannot be met or verified.
---

# Finish the actual request

This skill's workflow calls belong to the main agent. A delegated worker returns its bounded findings to the parent instead.

Check the current request and plan: hard requirements supported by evidence, intended scope complete, relevant preservation checked, soft limitations accurately described. Intermediate preparation does not finish a larger editing request. Budget, elapsed effort, a successful tool or a positive review alone does not establish completion.

## Choose the truthful outcome

| Actual result | Completion |
|---|---|
| Playback modified and requirements met | Load `run-python` (`render_mix()`) and `workflow-finish`; render, check the current result, then finish with that `render_id` and a concise summary. |
| Explicitly requested standalone processed/generated asset, Playlist unchanged | Load `workflow-finish`; finish without `render_id`, identifying the validated sample IDs and limitations. |
| Analysis or justified no-op, Playlist unchanged | Load `workflow-finish`; finish without `render_id`, stating findings or why no change was appropriate. |
| Hard requirement failed, essential evidence missing or requested precision unsupported | Load `workflow-stop` and stop with the concrete unmet condition. |

When arrangement affects balance or timing, use `reviewing-audio` on the final audio. If playback changes after review/export, refresh the affected evidence and render before finishing. A stale render or unchanged original Playlist cannot stand in for a newly created asset. Workflow tools do not render or review for you.

Summarize what changed, what was checked, the delivered render or asset IDs, and any material limitation. Do not claim to have heard or verified something without matching evidence. Complete the plan according to the actual outcome; ending with prose alone leaves the task incomplete.

Stopped, incomplete, failed and interrupted turns restore previous playback while keeping candidate assets. Successful turns retain their arrangement; the next turn has a fresh task and budget. Use historical evidence only for its original objects and questions.
