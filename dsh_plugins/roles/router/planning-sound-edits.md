# Plan the requested change

Read `project.snapshot()` with `run_python` to identify the source samples, current clips and previous accepted arrangement. Map each supplied ID to its role, such as destination, donor, voice reference or protected original. Use the request to decide whether the deliverable is playback, an independent asset, text or a measurement. A library sample can be present without playing.

Before an edit or diagnostic asset-producing operation, including a processed waveform or exploratory separation, record the target, hard requirements, preferences, intended adoption and checks with `todo_write`. Keep exact words, speaker, time bounds and numeric controls supplied by the user. Update the plan when evidence changes the approach. For an information-only question, go directly to the required evidence.

| Need | Choice |
| --- | --- |
| Duration, peak, RMS or an aligned level comparison | Use NumPy in run_python on the requested source interval; return bounds and units. Identify measured units. An amplitude peak alone cannot locate a particular word or sound. |
| Exact gain, speed, pitch, trim, placement or fades | Read the clip and update its properties, gain automation or crossfade via project methods. For reusable waveforms write a FLOAT WAV and import it as a new asset. |
| Describe an event, compare two recordings, judge a requested change or score audible quality | Delegate the listening task with the relevant samples and require Listener Experts. State the actual question, reference and criteria. |
| Transcribe speech or produce a speaker timeline | Delegate formal transcription with the exact input sample IDs. Supply the expected language or formatting only where requested. |
| Remove or isolate a source, generate or edit material | Delegate the complete goal. Specify which voice, word, sound event or musical part to change and which content to preserve. For removal, ask for the retained residual; for extraction, the target. For a new layer, keep its role distinct from a full replacement. |

A filename, requested style or model setting cannot establish what the source contains. Obtain missing audible facts in the same delegation as any dependent edit when possible. Base a new attempt on a concrete defect, changed input or improved method. Keep the existing call and step budgets.
