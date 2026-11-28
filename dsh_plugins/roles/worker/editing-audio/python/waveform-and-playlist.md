# Measure waveforms and edit the Playlist in Python

Use `run_python` with `project.sample(id)` for measurements and waveform edits. Its data is frames by channels. Report the interval, units and result. To publish a processed waveform, write a FLOAT WAV in the working directory and register it with `project.import_asset(path)`. Verify the result against the requested numeric change.

For placement, gain, trim, automation and crossfades, edit the private Playlist with the project methods described by `run_python`. Read the existing gain before multiplying it. Read back the saved arrangement in a subsequent call. Use `result = render_mix()` for a combined deliverable and publish its returned `sample_id`.
