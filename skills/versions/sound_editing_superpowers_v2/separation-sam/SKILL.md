---
name: separation-sam
description: Use when calling sam-separation-tool to extract or remove a described sound source while retaining both target and residual.
---

# sam-separation-tool

Separate an existing AudioSample into a **target** AudioSample and a **residual** AudioSample. Separation never changes Playlist playback.

## Usage rules

- Supply factual audible descriptions from observations, not filenames, benchmark labels, or desired outcomes. Avoid overly generic descriptions like "background" when they may capture protected content.
- Disambiguate `"music"` before separating: `"music"` in an instruction can mean either pure instrumental accompaniment or a complete song (singing vocals + instruments). When the source audio contains other sounds besides music and singing (e.g., environmental noise, sound effects, or spoken speech) and the singing and instruments belong together as one song, a request to extract `"music"` usually refers to the whole song (vocals + accompaniment together) rather than instrumental-only—include the singing in the target description (or set the unwanted non-musical sound as `target` and adopt `residual` when appropriate) instead of stripping out the vocals.
- Choose the simpler, more cohesive sound source as `target` rather than a complex mixture of multiple sources. When the instruction asks to extract a heterogeneous mixture (e.g., noisy background containing footsteps, doors, and music) alongside a distinct source (e.g., singing vocals), set the distinct source (`singing vocals`) as `target` and adopt the `residual` output instead.
- Diagnostic separation to identify a faint or masked source still creates assets and requires a recorded provisional plan (`todo_write`) before calling.
- Use SAM when keeping or inspecting the residual is required (for musical-only extraction where no residual is needed, `separation-ace-step` may suffice).

## Output and verification

- Target and residual need **not** sum exactly to the input, and output channel formats may differ.
- A high target score does **not** assess residual quality or preservation. Verify **every** retained output (target and/or residual) before adopting it.
- When adopting separated/edited parts back into an existing playing Clip, replace the original Clip (`playing-update` / `playing-replace`) rather than adding over it, to avoid doubling content.
