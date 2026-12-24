# Isolate a sound or keep the remainder

Call `sam-separation-tool` directly with the source `sample_id` and a concise `description` of the sound to isolate, such as “door slamming”. For extraction select `target_id`. For removal of that sound select `residual_id` from the same pair. SAM Judge and CLAP rank targets.

For a listening assessment, compare the selected ID against the original. Check the residual for leakage and damage to protected sounds. Follow any requested order of control and candidate checks. Report which stem you deliver.

When the tool result includes `predicted_spans` (`start_seconds`, `end_seconds`), prefer those spans as the timing reference for the isolated target rather than inferring bounds solely from the `target_id` waveform envelope, which can suffer from low-level tail bleed.
