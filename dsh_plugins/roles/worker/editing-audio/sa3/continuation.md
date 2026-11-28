# Extend the end of non-speech audio

Call `StableAudio-edit-tool` with `mode: "continuation"`, `sample_id` and `instruction`. Set `target_duration` to the final total length, longer than the source and at most 380 seconds.

The result contains the original section and the extension. Check the transition at the source end and measure the returned duration with `run_python`.
