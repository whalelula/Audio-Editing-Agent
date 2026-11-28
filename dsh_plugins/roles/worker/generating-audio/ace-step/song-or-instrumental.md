# Generate a song or instrumental track

Call `ACEStep-generate-tool` with `instruction` and `target_duration` (10–600 seconds). For a sung song, preserve supplied `lyrics` verbatim, including line breaks, and pass the requested `vocal_language`. For instrumental music, set `instrumental` to true and omit vocal lyrics.

Pass supplied `bpm`, `keyscale` and `timesignature` in their own fields. Use `reference_sample_id` only for a style reference. Listen for the requested lyrics, instrumentation and style on the output when assessing it.
