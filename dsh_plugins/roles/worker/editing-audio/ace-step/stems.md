# Extract or add musical parts

To extract one existing stem, call `ACEStep-separate-tool` with the music `sample_id`, matching `instruction` and one supported `track_name`. It returns one `sample_id`. For removal with a residual, use SAM.

To generate a new stem in the context of the track, use `ACEStep-edit-tool` in `lego` mode with `track_name`. Read `metadata.output_scope` before mixing. Full-length lego yields a stem. Local lego includes original audio outside `[start, end]`. Mix only the intended region when preserving the original elsewhere. For `complete`, supply the missing musical parts as `track_classes`. It returns the completed arrangement.
