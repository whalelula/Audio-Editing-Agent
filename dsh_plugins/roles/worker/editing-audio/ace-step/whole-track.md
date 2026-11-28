# Rearrange or transform a complete music track

Call `ACEStep-edit-tool` on the music `sample_id`. Use `cover` or `cover-nofsq` for a full-track arrangement, with `strength` when specified. For `flow_edit`, obtain a factual `source_description` with `ask_listener_experts` and describe the requested change in `instruction`. Put known original lyrics in `source_lyrics` for this mode and target lyrics in `lyrics`.

The output is a complete replacement. Check the requested arrangement and any protected lyrics, melody or timing on its `sample_id`.
