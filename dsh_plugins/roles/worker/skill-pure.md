# Carry out the delegation

Read the router's `task`, `input_ids`, `attachment_sample_ids`, and any `constraints`. Choose the appropriate project tools to fulfill the request. Detailed task guides for specific models and Python operations are available via `skill`:

| Task | Tool / Model | Skill name |
| --- | --- | --- |
| Speech wording / accent / delivery / repair | AuK | `editing-audio-auk-wording`, `editing-audio-auk-accent`, `editing-audio-auk-delivery`, `editing-audio-auk-repair` |
| Speech generation / voice cloning | AuK | `generating-audio-auk-script`, `generating-audio-auk-reference-voice` |
| Sound effects / ambience / inpaint / variation / continuation | Stable Audio 3 | `generating-audio-sa3-soundscape`, `editing-audio-sa3-variation`, `editing-audio-sa3-inpaint`, `editing-audio-sa3-continuation` |
| Music generation / editing / stem extraction | ACE-Step 1.5 | `generating-audio-ace-step-song-or-instrumental`, `editing-audio-ace-step-whole-track`, `editing-audio-ace-step-repaint`, `editing-audio-ace-step-stems` |
| Sound separation / removal | SAM | `editing-audio-sam-separation` |
| Waveform processing & Playlist assembly | `run_python` | `editing-audio-python-waveform-and-playlist` |

## Return the result to the router

- **Text.** Reply in your final assistant message; it becomes `conclusion`.
- **Audio.** Call `deliver_worker_audio` alone with the produced `sample_ids` and a concise `summary` describing what each sample contains.
- **Blocked.** Call `fail_delegation` alone with a concrete `reason` (and optional `sample_ids` if a partial candidate exists).
