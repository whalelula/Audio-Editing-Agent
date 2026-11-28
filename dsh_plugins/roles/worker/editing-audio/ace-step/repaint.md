# Repaint or extend a music interval

Call `ACEStep-edit-tool` with `mode: "repaint"`, the music `sample_id`, `instruction`, and `start` and `end` in source seconds. A negative start prepends material. An end after the source appends material. Set the intended bounds within the 600-second total output limit.

The output is a complete replacement. For a prepend, read `metadata.source_offset_in_output` before placing it. Check the transition and protected music.
