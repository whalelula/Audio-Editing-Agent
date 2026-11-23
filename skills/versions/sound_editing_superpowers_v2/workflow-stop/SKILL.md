---
name: workflow-stop
description: Use when calling workflow_stop (main agent only) when hard requirements fail, essential evidence is missing, or requested precision is unsupported.
---

# workflow_stop

Explicitly stop the main audio request when it cannot be truthfully completed (main agent only; workers must never call workflow tools).

## Usage rules

- Call `workflow_stop` when a hard requirement fails, essential facts/evidence remain unavailable after useful supported checks, or the requested precision/capability is unsupported.
- State the concrete unmet condition honestly; never weaken a failed hard requirement into a soft objective.
- Reserve enough audio-call budget so `workflow_stop` can still be called; spending the last call on another probe loses the current arrangement.
- Stopped turns restore previous playback while keeping candidate assets.
