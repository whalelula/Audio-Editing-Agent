# Isolate a sound or keep the remainder

Call `sam-separation-tool` directly with the source `sample_id` and a concise `description` of the sound to isolate, such as “door slamming”. For extraction select `target_id`. For removal of that sound select `residual_id` from the same pair. SAM Judge and CLAP rank targets.

For a listening assessment, compare the selected ID against the original. Check the residual for leakage and damage to protected sounds. Follow any requested order of control and candidate checks. Report which stem you deliver.

When the tool result includes `predicted_spans` (`start_seconds`, `end_seconds`), prefer those spans as the timing reference for the isolated target rather than inferring bounds solely from the `target_id` waveform envelope, which can suffer from low-level tail bleed.

## Judging `residual_id` vs. custom DSP and protecting foreground events

- **Do not reject `residual_id` over channel or waveform-correlation mismatches.** SAM outputs may be mono or differ in phase from the original stereo recording, so low sample-level correlation (`r`) or low global `target_id` RMS does not mean separation failed. When `sam-separation-tool` returns a well-scored separation (e.g. `JudgeOverall >= 4.0`) for a removal task, directly A/B-listen to `residual_id` against the original via `ask_listener_experts` before considering custom DSP. Do not replace a clean SAM `residual_id` with sparse narrow-window DSP transient gating unless listening confirms the residual fails to remove the target or damages protected foreground audio.
- **Do not apply blind broadband attenuation across `predicted_spans` on mixed scenes.** `predicted_spans` mark where the described target occurs; they are not a safe broadband ducking mask for background replacement. Never attenuate an entire `predicted_spans` interval by `-10 dB` or more directly on the full source mixture without verifying (via `run_python` foreground energy checks and narrow-window listening) that overlapping protected foreground events (speech, impacts, explosions, lead melodies) are not crushed, and verify that any replacement ambience bed does not mask foreground clarity.
