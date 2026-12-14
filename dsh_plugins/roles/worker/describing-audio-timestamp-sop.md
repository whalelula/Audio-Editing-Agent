# Describe, locate or compare sounds

If locating an occurrence serves an eligible model edit, its integrated pre-check can identify the target on the source. For a standalone location or description question, including topics and overall impressions, call `ask_listener_experts` on the actual recording. Give its `sample_id` and a neutral `question`. When similar events repeat, ask for each occurrence, its source time and the audible cue that distinguishes it. Omit `criteria` for description. For a comparison include `reference_sample_id`. For unrelated recordings that each need a description, obtain one listening round for each.

Report each event together with its source time or range and the audible cue MOSS describes. Quote the original observation with its reported precision. Attribute Qwen’s interpretation separately.

If the disagreement would change where to edit, call `ask_listener_experts` separately on each candidate interval, one call at a time. Set `sample_id`, `start_seconds` and `end_seconds` for that interval. Use the same neutral `question` each time, for example “What sounds are audible in this excerpt, when do they occur, and what do they sound like?” Compare the replies in source time. If the evidence still cannot identify the requested occurrence, report the competing intervals and the uncertainty to the router. Leave the disputed location unedited.

Use `run_python` on the relevant source interval for a numeric duration or level. Use the transcription procedure for formal transcripts or speaker timelines.

## Modality-routed timestamp localization (SOP)

Choose the primary timestamp anchor by acoustic modality, then refine boundaries with local evidence before cutting:

- **Speech, spoken phrases, speaker turns, or accompanied vocals (`speech`, `music-speech`):** Use `moss_transcribe` as the primary coarse anchor to establish a utterance-level region of interest (ROI). Treat MOSS `segments` as coarse speaker turns (never assume segment count equals lyric-line or clause count), and do not cut directly from a single full-track Listener Expert timestamp. Refine sub-turn word, phrase, or lyric-line boundaries inside the ROI using local energy/silence valleys (`run_python`) combined with 1-2 bounded narrow-window `ask_listener_experts` probes (`start_seconds`/`end_seconds`).
- **Non-speech sound events or dense multi-modal mixtures (`sound`, `sound-music-speech`):** Use Listener Expert as the primary coarse anchor to establish an ROI, then refine the exact onset/offset within roughly +/-1.5 s of that ROI using local waveform energy envelopes (`run_python`) and narrow-window listening probes. Do not use `moss_transcribe` to locate non-speech sound effects, and do not rely on a SAM `target_id` waveform envelope alone as an exact timestamp on short or complex sound events (residual bleed often stretches the offset).
- **Music or sustained instrumental stems (`music`, `sound-music`):** When `sam-separation-tool` is run, use its returned `predicted_spans` alongside Listener Expert observations to cross-check start and end boundaries.

## Cross-tool disagreement verification

When locating speech or vocal edits, if Listener Expert's reported interval disagrees with the corresponding `moss_transcribe` turn by more than ~1.5 s, do not blindly adopt either timestamp. Run bounded narrow-window `ask_listener_experts` probes (`start_seconds`/`end_seconds`) straddling the competing candidate boundaries to verify what is actually audible before committing the edit.
