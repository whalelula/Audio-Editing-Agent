# Edit and assemble audio

Read the matching task page with `skill`. Match the input ID, requested change and protected material before choosing an operation.

| Request | Model or tool | Skill name |
| --- | --- | --- |
| Replace, insert or delete spoken words | AuK | `editing-audio-auk-wording` |
| Reduce a Chinese accent to standard Mandarin | AuK | `editing-audio-auk-accent` |
| Change emotion, voice qualities or vocal delivery | AuK | `editing-audio-auk-delivery` |
| Repair noise, reverberation, clipping or dropouts in speech | AuK | `editing-audio-auk-repair` |
| Match a given voice recording while preserving the content source’s words | AuK | `generating-audio-auk-reference-voice` |
| Transform a whole sound or instrumental recording | SA3 | `editing-audio-sa3-variation` |
| Regenerate selected intervals | SA3 | `editing-audio-sa3-inpaint` |
| Extend the end of a sound or instrumental recording | SA3 | `editing-audio-sa3-continuation` |
| Rearrange or transform a complete music track | ACE-Step 1.5 | `editing-audio-ace-step-whole-track` |
| Regenerate, prepend or extend a musical passage | ACE-Step 1.5 | `editing-audio-ace-step-repaint` |
| Extract a musical stem, generate a part or fill missing parts | ACE-Step 1.5 | `editing-audio-ace-step-stems` |
| Isolate a described sound or remove it and keep the remainder | SAM | `editing-audio-sam-separation` |
| Measure, process waveforms, place clips, apply gain or render a mix | `run_python` | `editing-audio-python-waveform-and-playlist` |

For an event edit, verify the requested occurrence and its neighbors. When listening judgments disagree about its location, follow `describing-audio`. After a correction, check the revised sample. In the handoff name the output, its source and any effects already applied.

**Zero-hit / empty-separation backtracking:** when a separation or detection pass returns a near-silent target (energy close to the noise floor or residual virtually identical to the source), do not immediately conclude that the requested target is absent. Return to `original_user_request` and your open-ended listening description, enumerate plausible acoustic meanings of the user's wording across speech, music and sound-effect modalities (e.g. an instrument vs. a mechanical or environmental sound), and retry with alternative or broader acoustic descriptions before reporting absence.
