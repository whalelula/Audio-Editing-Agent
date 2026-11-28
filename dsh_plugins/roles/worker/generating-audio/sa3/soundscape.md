# Generate effects, ambience or instrumental sound

Call `StableAudio-generate-tool` with the requested `target_duration` in seconds (greater than 0 and at most 380). In `instruction`, describe the audible events, their order and texture, or the instruments and musical pattern. Timing in the description guides generation. Use `run_python` for exact placement of a generated layer.

Check event order and any requested exclusions on the returned sample. For an overlay, publish the independent layer or the rendered mix according to the brief.
