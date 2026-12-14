# Transcribe speech with speaker turns

For a formal transcript, call `moss_transcribe` with the exact `sample_id` of each requested source, including every entry in `transcript_input_ids`. MOSS-Transcribe-Diarize processes the whole recording and returns `segments` with `speaker`, `start_seconds`, `end_seconds` and `text`. Treat speaker labels as local to that recording.

Read the returned turns and preserve overlaps. When audio evidence would help resolve uncertain words or speaker transitions, ask `ask_listener_experts` a separate listening question identifying the relevant source and intervals. In your final text identify the source, speaker and time for any supported correction or uncertainty. The router also receives the original MOSS segments for each listed input.

MOSS-Transcribe-Diarize supplies the formal transcript. If the router also requests a content summary, an evaluation of intelligibility or an acceptance decision, use Listener Expert for that part. Keep corrections to individual turns identifiable alongside the original transcript. Segment bounds alone do not locate individual word cuts.

Before an AuK speech edit, obtain this evidence for its source. Before voice-reference generation, obtain it for the voice reference. Omitting AuK's optional `transcript` uses those same-source segment texts. Pass corrected text when the recording supports a correction. An empty string denotes confirmed absence of speech and still requires a successful MOSS result for that sample. If `moss_transcribe` genuinely fails after attempting on a sample, report the affected recording and error; for an AuK edit or reference-voice generation you may then obtain verified spoken wording via `ask_listener_experts` and pass an explicit non-empty `transcript` argument rather than abandoning AuK for crude manual phoneme splicing or pitch-shift DSP.

## Segment boundaries and verification

Treat MOSS-Transcribe-Diarize `segments` as coarse speaker-turn chunks rather than fine-grained sentence, lyric-line, clause, or word boundaries. A single returned turn often merges multiple consecutive clauses, sentences, or sung lines.

- **Sub-turn localization and trimming:** Whenever the task depends on fine-grained verbal or musical boundaries (clause, phrase, or lyric-line cuts), do not rely on the MOSS segment count or turn boundaries alone. Cross-check candidate boundaries with narrow-window `ask_listener_experts` checks, and on music/accompanied recordings separate the vocal stem (`sam-separation-tool`) when accompaniment obscures vocal phrasing.
- **Full-coverage sanity check:** When the task requires extracting or trimming a subset of a recording, if the interval inferred from MOSS segments covers almost the entire source duration, treat that as a likely coarse-segmentation artifact rather than a valid cut; re-verify the actual boundaries before delivering.
