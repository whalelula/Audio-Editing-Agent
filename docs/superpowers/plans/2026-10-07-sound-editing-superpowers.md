# Sound editing superpowers — speech implementation

Spec: the user-approved conversational plan, 2026-10-07.

Replace the single speech skill with eight cooperating skills. DSH chooses and revises its own operations; no fixed pipeline, new scheduler, audio API changes or legacy speech entrypoint. Default and speech profiles use this bundle. Other modalities remain outside this change.

## Global constraints

- Branch `feat/sound-editing-superpowers`, based on `a705a25`, isolated worktree.
- Bundle `skills/sound_editing_superpowers`; core `using-sound-editing-superpowers`.
- Use existing environments, model weights, tools, native skills, todo and worker facilities.
- No human questions during a run. Reasonable aesthetic assumptions are recorded; unresolved essential facts cause an explicit stop.
- Analyze according to information needs; numeric requests do not require listening. Record an editable plan before audio/playback mutation.
- Declare hard requirements and soft objectives before editing. Never weaken failed hard requirements.
- Begin with one candidate, expand on evidence, stop based on cause/improvement/budget rather than a universal retry count.
- Only the parent edits playback or ends the project; optional workers analyze, prepare assets or review bounded questions.
- Completed playback edits export the current Playlist; analysis and explicit asset-only requests can complete without a render. No new backend gate.

## Review focus

Evidence must refer to the correct asset/render; transcripts cannot establish word timestamps. Source replacement must avoid baked effects twice. Evaluate retained residuals and actual arrangements. Soft objectives must not disguise hard failures. Missing evidence after compaction requires reloading/rechecking, not invented verification. Specialist skills must be reachable through the actual native loader without a file-reading tool.

### Task 1: Skills and configuration

Interfaces: eight flat discoverable SKILL bundles, one explicit native core; existing default/speech configuration selects the new bundle.

- [x] Observe old-skill behavior in eight pressure scenarios and record differences.
- [x] Add native loading tests and observe missing-bundle failures.
- [x] Author entry, analysis, planning, asset preparation, arrangement, review, correction and completion skills; remove the old speech file and update references.
- [x] Verify actual native discovery, selective loading and default configuration; commit.

### Task 2: Runtime and behavioral verification

Interfaces: existing native skill/todo/subagent/compaction APIs, unchanged Python audio contracts.

- [x] Exercise skill loading in workers and after compaction, together with current plan/permissions/completion regressions.
- [x] Independently forward-test numeric, ambiguity, baked DSP, hard/soft criteria, residual review, asset-only delivery and correction scenarios.
- [x] Correct only observed gaps; update user-facing documentation.

### Task 3: Real audio acceptance and final review

Interfaces: existing CLI, actual DSH/LLM, Qwen, AuK and SAM; existing source audio and fresh output directories.

- [x] Run five real tasks: numeric gain, word edit, TTS, background treatment and combined editing. Retain actual decisions, candidates, evidence, outputs and limitations.
- [x] Run the full test suite and independent branch review; fix substantive findings and verify.
- [x] Commit locally with validation evidence; preserve the branch/worktree. No automatic push or merge.
