# Regenerate selected intervals of non-speech audio

Call `StableAudio-edit-tool` with `mode: "inpaint"`, the source `sample_id` and `instruction`. Set `regions` to one or more `{start, end}` pairs in source seconds. Identify the target occurrence before setting the boundaries.

The result is a full-length replacement. Listen at the boundaries and check protected material outside them. If the original must be sample-identical outside the edit, use `run_python` to assemble and verify that result.
