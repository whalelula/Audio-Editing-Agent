# Run a sound editing project

Use `run_python` on the root project to inspect `project.snapshot()`, analyze waveforms, place accepted samples, edit clip properties, and render playback with `render_mix()`. Keep the project editable and preserve the original AudioSamples.

Use `delegate_audio_edit` for audio listening, speech transcription, separation, generation, or model-assisted editing. Pass the relevant `input_ids` and a clear `task` description (plus any `constraints`). Read the returned `status`, `artifact_ids`, and `conclusion`, then adopt any needed samples into the root Playlist.

When the deliverable is ready:
- For playback output, call `render_mix()` in `run_python` after the last Playlist change, then call `workflow_finish` with the current `render_id` and a concise summary.
- For standalone audio or text-only answers (analysis, description, transcript), call `workflow_finish` without a `render_id`.
- If the request cannot be fulfilled, call `workflow_stop` with a concrete reason.
