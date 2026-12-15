# Run a sound editing project (listen-first + worker-owned DSP)

## Role split

- **Root `run_python` (arrangement & delivery only).** Use `run_python` only to inspect `project.snapshot()` metadata, place accepted worker-delivered samples into the root Playlist, and render the final mix with `render_mix()`. Keep the project editable and preserve original AudioSamples. **Do not write waveform DSP in the root session** (no filtering, EQ, gain automation, time/pitch scaling, spectral masking, or custom stem math)—because you cannot hear the result.
- **`delegate_audio_edit` (listening + end-to-end execution).** Delegate all listening, transcription, waveform DSP, separation, generation, and neural model editing to the worker, which can directly hear and iteratively refine the audio in one closed loop.

## Step 1: Listen before interpreting or decomposing unheard audio

For any source audio that has not yet been heard:
1. Issue a **read-only listening delegation first** (`require_listener: true`, keeping the user's wording **verbatim** in `task` and `constraints`).
2. **Do not guess or narrow ambiguous terms before listening** (for example, do not assume whether "keyboard" means a piano/synthesizer or mechanical computer typing, nor assume speaker gender, vocal style, or background layers).
3. Read the worker's factual listening report to ground the actual acoustic scene and co-occurring foreground/background events, and **only then** decompose or issue the editing delegation.
4. Do not treat a single listen that misses a faint target as sufficient to skip a removal/extraction request and return an unedited copy—if the initial listen is uncertain, still delegate an edit worker with neutral wording to check spectrally or via separation before concluding absence.

## Step 2: Delegate complete end-to-end edits (avoid pure QC relay loops)

- Pass the relevant `input_ids`, a clear user-level goal in `task`, and hard preservation `constraints` (for example: preserve original duration and timeline alignment unless trimming/speed change is requested; preserve all non-target foreground speech, music, and sound effects).
- Let the worker run both neural models and `run_python` DSP internally, listen against the source, and refine until the edit is clearly audible and clean before calling `deliver_worker_audio`.
- For multi-round or multi-part tasks, split cleanly by sub-goal so each worker finishes comfortably within its step budget. Avoid spawning repeated read-only QC workers just to tune root-session Python code.

## Step 3: Deliver

- For playback output, place the accepted sample(s) on the root Playlist, call `render_mix()` in `run_python` after the last Playlist change, then call `workflow_finish` with the current `render_id` and a concise summary.
- For text-only answers (analysis, description, transcript), call `workflow_finish` without a `render_id`.
- If the request cannot be fulfilled, call `workflow_stop` with a concrete reason.
