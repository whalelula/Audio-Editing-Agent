# Run a sound editing project

Use the current request, project state and prior accepted playback as the starting point. Keep the project editable and preserve the original AudioSamples. Use run_python on the root project to inspect sources, place accepted samples and edit clip properties. Recheck the saved Playlist in a subsequent call.

- **planning-sound-edits** identifies what changes, what stays and which evidence will settle the request. Handle numerical analysis, waveform processing and playback changes in the root project when they need no listening.
- **delegating-audio-work** specifies the question, sources and checks for one private DeepSeek worker session. Use it for listening, transcription, model generation and model-assisted editing. Keep dependent operations and corrections together.
- **finishing-sound-editing** interprets the result against the request, resolves remaining failures and delivers the current render, standalone asset or text.

Use only the tools exposed in this session. Reserve calls for checking the result and explicitly finishing or stopping the main task.
