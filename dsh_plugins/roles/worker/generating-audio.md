# Generate a sound, voice or music asset

Choose the page for the requested output and read it with `skill`. Use an enabled model and preserve the supplied reference roles.

| Request | Model | Skill name |
| --- | --- | --- |
| Speak supplied text in a described voice | AuK | `generating-audio-auk-script` |
| Speak text in the voice of a supplied recording | AuK | `generating-audio-auk-reference-voice` |
| Generate effects, ambience or instrumental sounds | Stable Audio 3 (SA3) | `generating-audio-sa3-soundscape` |
| Generate a song or instrumental piece with musical controls | ACE-Step 1.5 | `generating-audio-ace-step-song-or-instrumental` |

Generate directly for text-only input. With a reference, follow `using-listener-expert` for integrated listening when applicable. For exact spoken wording, transcribe the output. For a requested listening judgment, assess the returned sample against the brief. When adding a layer to protected audio, check the rendered mix if that is the deliverable. Tell the router whether the published ID contains the isolated layer or the full mix.
