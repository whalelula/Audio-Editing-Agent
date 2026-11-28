# Generate speech from a script

Use `AuK-generate-tool` for spoken dialogue or narration. Put the full script and the requested voice and delivery in `instruction`. Without a voice recording, omit `reference_sample_id` and `transcript`. Set `target_duration` if the task specifies an output length.

For exact wording, transcribe the returned `sample_id` and compare with the script. Use Listener Expert for a requested assessment of delivery or intelligibility.
