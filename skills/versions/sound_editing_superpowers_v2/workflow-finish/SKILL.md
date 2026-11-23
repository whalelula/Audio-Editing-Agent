---
name: workflow-finish
description: Use when calling workflow_finish (main agent only) to deliver a verified playback render, standalone asset, or analysis/no-op result.
---

# workflow_finish

Explicitly complete the main audio request (main agent only; workers must never call workflow tools).

## Usage rules

- **Playback modified**: requires a **current** `mixing-render` `render_id` after all playback changes and required final checks. Never pass a stale render ID.
- **Standalone asset-only delivery** (explicitly requested, Playlist unchanged) or **analysis / justified no-op**: finish without `render_id`, stating the validated sample IDs or findings.
- Do not call `workflow_finish` if a hard requirement failed, essential evidence is missing, or requested precision is unsupported—use `workflow-stop` instead.
- Summarize what changed, what was checked, delivered render/asset IDs, and any material soft limitations. Ending with prose alone leaves the task incomplete.
