---
name: arranging-audio-clips
description: Use when adopting selected assets, changing playback gain, speed, pitch or bounds, or arranging AudioClips on the Playlist.
---

# Arrange playback

Only the main agent changes Playing. Read current clips (`playing-inspect`) and candidate metadata before adopting a source. Load the relevant Playing tool skills (`playing-add`, `playing-update`, `playing-replace`, `playing-remove`, `mixing-render`) for exact parameter semantics and adoption rules.

## Adopt without duplicating changes

- New sessions start with an empty Playlist; later turns retain accepted arrangements. Update intended instances and preserve unrelated clips, references and properties.
- DSP-baked effects must not be applied twice: use `playing-update` to atomically swap `source_id` and reset only the corresponding baked Clip properties. Use `playing-replace` only when existing properties fit every new source.
- For separated/edited sources plus residual, replace the original Clip if it is already playing; adding parts over that Clip doubles content. On an empty Playlist, add only the selected parts needed for output. Review retained residuals as well as targets.
- Inspect model output meaning (`output_scope`, `source_offset_in_output`) before adding layers. Whole edited results replace an existing source Clip, or are added once when no such Clip exists; independent generated stems can be added.
- In multi-input tasks, library/reference assets stay silent until explicitly placed. Transfer only the requested donor sources; inspect the final mixture against destination and donor requirements.

Check actual properties, source references, duration and output peak. Where arrangement changes audible balance, overlap or timing, `reviewing-audio` must assess the rendered result (`mixing-render`). `finishing-sound-editing` owns final export and completion.
