# Transcribe speech with speaker turns

For a formal transcript, call `moss_transcribe` with the exact `sample_id` of each requested source, including every entry in `transcript_input_ids`. MOSS-Transcribe-Diarize processes the whole recording and returns `segments` with `speaker`, `start_seconds`, `end_seconds` and `text`. Treat speaker labels as local to that recording.

Read the returned turns and preserve overlaps. When audio evidence would help resolve uncertain words or speaker transitions, ask `ask_listener_experts` a separate listening question identifying the relevant source and intervals. In your final text identify the source, speaker and time for any supported correction or uncertainty. The router also receives the original MOSS segments for each listed input.

MOSS-Transcribe-Diarize supplies the formal transcript. If the router also requests a content summary, an evaluation of intelligibility or an acceptance decision, use Listener Expert for that part. Keep corrections to individual turns identifiable alongside the original transcript. Segment bounds alone do not locate individual word cuts.

Before an AuK speech edit, obtain this evidence for its source. Before voice-reference generation, obtain it for the voice reference. Omitting AuK's optional `transcript` uses those same-source segment texts. Pass corrected text when the recording supports a correction. An empty string denotes confirmed absence of speech and still requires a successful MOSS result for that sample. If required transcription is unavailable or fails, report the affected recording and reason.

## Segment boundaries and verification

Treat MOSS-Transcribe-Diarize `segments` as coarse speaker-turn chunks, not exact lyric-line, clause, or word-level cut points. A single segment often merges multiple consecutive lyric lines or clauses (for example, two short sung lines grouped into one turn).

- For **music/lyric localization or trimming** (e.g. "first two lyric lines", "extract one chorus line"), do not treat the MOSS segment count as the lyric-line count. Cross-check by separating vocals (`sam-separation-tool` with `singing vocals`) and/or asking `ask_listener_experts` on narrow windows around candidate cut points before trimming.
- **No-op / full-duration sanity check:** When the task asks to trim or extract a subset of the recording (such as specific lyric lines or a phrase), if the interval inferred from MOSS segments covers almost the entire source (for example >= 95% of source duration), do not deliver the uncropped source audio. Treat that as a coarse-segmentation warning and re-verify the true boundaries with vocal separation and targeted listening.
