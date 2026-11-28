# Describe, locate or compare sounds

If locating an occurrence serves an eligible model edit, its integrated pre-check can identify the target on the source. For a standalone location or description question, including topics and overall impressions, call `ask_listener_experts` on the actual recording. Give its `sample_id` and a neutral `question`. When similar events repeat, ask for each occurrence, its source time and the audible cue that distinguishes it. Omit `criteria` for description. For a comparison include `reference_sample_id`. For unrelated recordings that each need a description, obtain one listening round for each.

Report each event together with its source time or range and the audible cue MOSS describes. Quote the original observation with its reported precision. Attribute Qwen’s interpretation separately.

If the disagreement would change where to edit, call `ask_listener_experts` separately on each candidate interval, one call at a time. Set `sample_id`, `start_seconds` and `end_seconds` for that interval. Use the same neutral `question` each time, for example “What sounds are audible in this excerpt, when do they occur, and what do they sound like?” Compare the replies in source time. If the evidence still cannot identify the requested occurrence, report the competing intervals and the uncertainty to the router. Leave the disputed location unedited.

Use `run_python` on the relevant source interval for a numeric duration or level. Use the transcription procedure for formal transcripts or speaker timelines.
