# DSP plugin and source-end editing implementation plan

> Execution: superpowers:executing-plans, with test-driven-development and a final independent review.

**Goal:** Materialize deterministic DSP as new AudioSamples and let Playing use the same processing core, including non-destructive tail trimming.

**Architecture:** Immutable AudioSamples; AudioClip owns source-relative playback bounds. A common audio-only processor serves both the DSP tool and Playlist rendering. The `dsp` plugin exposes one tool and follows the existing registry, configuration and DSH registration paths.

**Spec:** User-approved plan in this document. No EQ, reverb or fades. Keep all six Playing tools, initial input Clip, multi-turn Playlist, and soft two-stage skill guidance. Prefer Clip attributes for playback-only changes. Use DSP when a processed asset must be reused or sent to another model.

## Global constraints

- Work only in `.worktrees/dsp-plugin`, branch `feat/dsp-plugin`, based on `375fe58`.
- Reuse installed NumPy/SciPy, SoundFile and FFmpeg Rubber Band; no environment installation or upstream DSH changes.
- `source_end: float | None = None` is in original-source seconds; null/missing means source duration. Require `0 <= source_offset < effective_end <= source.duration` and nonzero rounded source/output frame spans.
- Clip duration is `(effective_end-source_offset)/playback_rate`. Crop before time/pitch processing. Preserve positional constructor compatibility by appending the new field.
- Preserve original sample data, source format, float WAV outputs, no normalization, existing output limits, and all-or-nothing Clip replacement.
- New tool: `dsp_apply(sample_id, source_offset=0, source_end=None, gain=1, playback_rate=1, pitch_semitones=0)`; return `sample_id`, `duration`, `sample_rate`, `channels`, `peak`, `over_full_scale`.
- DSP consumes normal tool budget, no model budget; never changes Playlist. Completed candidate assets retain existing rollback behavior.
- Playing calls the shared Python DSP, not the public plugin tool; disabling DSP must not disable rendering.
- Explicit replacement preserves bounds and properties; caller uses one playing_update to reset baked effects and bounds when appropriate.

## Review focus

- Legacy version-5 records without source_end must render and reload unchanged.
- Trimmed-away signal must not enter Rubber Band lookahead; sample rounding must not create empty audio.
- Cancellation must reap FFmpeg even when it fills pipes, and not register a partial asset.
- Disabled DSP must not break DSH readiness or Playing; enabled DSP works without model services.
- Independent SDK output must never overwrite the source worktree's plugin build.

### Task 1: Playback bounds and shared audio core

**Files:** audio/types.py, audio/project.py, audio/dsp.py; tests/test_source_end.py and existing audio tests.

**Interfaces:** AudioClip.source_end and a shared source-bound duration helper; process_sample operates on AudioSample with existing playback parameters and optional output format. render_clip delegates without changing processing order.

- [x] Write tests for trimming, derived duration, legacy loading, nullable reset, replacement validation, rounding and actual DSP output.
- [x] Run tests and observe missing-feature failures.
- [x] Implement bounds, serialization, shared processing and output validation.
- [x] Run focused audio tests; correct only assertions invalidated by the new optional field.

### Task 2: DSP execution and cancellation

**Files:** audio DSP process lifecycle, execution/tools.py, execution/registry.py, operations documentation; tests/test_dsp_tools.py and tests/test_dsp_process.py.

**Interfaces:** Cancellable DSP runner with timeout and optional injection into Project render/export. ToolExecutor owns one runner per turn and cancels/closes it alongside clients. dsp_apply imports a completed FLOAT WAV, records operation and returns the declared metadata.

- [x] Write failing tests for tool output, unchanged Playlist/source, provenance, limits, budgets and cancelled/failed execution.
- [x] Write a controlled real-child test for cancellation and timeout cleanup.
- [x] Implement tool and shared subprocess cancellation, preserving direct Python use without execution dependencies.
- [x] Run focused execution and audio tests.

### Task 3: Plugin integration, guidance and complete verification

**Files:** configuration/defaults/profiles, dsh plugin registration and readiness, external prompts, skills, docs, DSH integration tests.

**Interfaces:** dsp domain and dsp_apply visible in effective catalog; playing_add/update accept source_end; descriptions correspond exactly to input schemas.

- [x] Write failing catalog/profile tests and a real DSH + mocked LLM flow covering DSP, Playing and rendering.
- [x] Register plugin, update descriptions/configuration/skills, and correct the existing playing_add source_id mismatch.
- [x] Correct stale test max_tokens=8192 to verify actual configuration; do not change configured 32768.
- [x] Run Node typecheck/build in private SDK, full Python suite, git diff checks, and independent branch review; fix substantive findings and verify again.
- [x] Commit the completed implementation locally; do not merge or push.

## Verification result

- Full Python suite: 875 passed, 1 skipped, 2 existing dependency deprecation warnings (442.97s). The skipped SAM module requires PyTorch in its separate Conda environment.
- Native DSH integration used a simulated LLM endpoint; DSP audio processing and child-process cancellation tests used real local execution.
- Node typecheck and plugin build passed in the isolated SDK.
- Independent review finding on mixed-rate, subframe Clips was fixed and verified for add/update/replace; original worktree remains clean.
