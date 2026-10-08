---
name: working-with-music
description: Use when instrumental music, songs, sung lyrics, instruments, musical style, structure, tempo, key or beat placement are targets or protected content.
---

# Work with music and songs

Establish the requested musical difference and protected material: melody/notes, rhythm, harmony, instruments, lyrics, vocal identity, structure, duration and unrelated sources. “Jazz style” can permit changes that “same melody on guitar” forbids. Do not add strict note preservation to a free style change or weaken an explicit preservation requirement.

Use focused neutral omni-lens questions to establish audible facts. Do not put known note counts, expected changes or a desired conclusion into listening questions. With `omni_compare`, A and B receive the same question independently; DSH compares the returned facts. MOSS uses native ordered A/B inputs and can provide additional musical evidence, not a correctness verdict. For songs, request the actual sung lyrics and distinguish lead/backing vocals from spoken speech. A spoken transcript may omit singing; instrumental/voice labels do not prove lyrics. Exact notes, downbeats, BPM or key require suitable evidence; model descriptions and generation parameters are not measurements.

## Estimated notes and musical evidence

When enabled, use `omni_music_transcribe` for MuScriptor estimated notes/instrument groups and `omni_music_analyze` for MOSS musical observations. Each A or B input independently must be at most 30 seconds. Select source ranges explicitly; these tools reject longer inputs instead of silently truncating. `completion_status`, covered bounds and provenance must accompany the findings. Partial transcription produces no complete registered MIDI; empty notes can reflect a model miss.

A complete transcription registers immutable MIDI bound to exactly one sample/render and source-frame interval. `dsp_midi_summary` gives bounded statistics; `dsp_midi_query` queries interval-overlapping estimated notes with pages of at most 500; `dsp_midi_compare` compares two registered transcriptions. MIDI cannot be imported, edited, resynthesized or rebound to changed audio. Analyze the new output separately even if only pitch or speed changed. Reuse a cache only for the same inputs, range, model configuration and parameters; cache hits are not additional independent evidence.

Note count, instrument labels, pitch and timing are estimates. `end_estimated` marks synthetic or clipped ends, and missing/extra notes may occur. MIDI comparisons use exact pitch and explicit onset/offset tolerances relative to each selected interval's start, without inferred alignment, transposition or time stretch. Report those tolerances and matched/unmatched estimates; a mismatch is evidence to investigate, not a universal correctness score. For musical attack/decay, `dsp_transients` and `dsp_envelope` describe candidates and waveform measurements, not physical attack time or RT60.

Returned MIDI, beat and DSP times already use source seconds. Add no offset to them. MOSS prose timestamps remain local to each input excerpt; translate them with that input's `source_offset_seconds` exactly once if reporting source time. Map source positions through clip offset, playback rate and Playlist position only when arranging playback. A local excerpt does not establish full-song structure or preservation outside its coverage.

Keep Qwen/MOSS disagreements visible, including instrumental/vocal identity and A/B attribution. Neither confidence, a fluent answer nor repeated agreement proves accuracy. Compare relevant independent evidence and report what remains unknown.

## Generation and editing

Use selecting-audio-models to choose the supported route. Provide complete explicit lyrics unchanged in the lyrics field, instrumental/vocal intent and any requested musical controls. Style references are distinct from source audio. Do not infer singer identity matching from a style reference or pass a song to AuK as ordinary speech.

| Operation | Output and adoption |
|---|---|
| Cover or whole-source transformation | Complete regenerated music asset; adopt as a replacement and verify protected qualities. Flow edit needs a factual source description. |
| Repaint/inpaint | Whole result, not a patch-only stem; use reliable source bounds and inspect transitions and outside preservation. |
| Musical extension | Inspect reported source_offset_in_output when prepending; continuation duration meanings differ by model. |
| ACE full-length lego | A new named stem; add only after assessing it with the protected source. |
| ACE local lego | Also contains original audio outside the region; inspect output_scope and do not sum the whole result over the original. |
| ACE complete | Fills requested musical parts; it does not extend time. |
| Musical extraction | ACE returns the selected part only; use SAM when retaining or inspecting a residual is required. |

“At 1.1 times speed” or “up two semitones” are exact Playing/DSP controls. “Make it faster jazz” is a musical intent, not automatically a fixed speed factor. For beat-synchronized additions, establish supported beat positions before arranging clips; do not substitute evenly spaced guesses for observed downbeats. A short generated layer can be reused at verified positions.

When available, `omni_beats` returns BeatThis beat/downbeat estimates on the source timeline. Check the relevant rhythm with a focused local listen, especially short clips, pickups or ambiguous meter. Repeated broad listening questions are not a more precise clock. Map verified source positions through each clip's offset, position and playback rate before placing hits. Generate one isolated hit when that meets the request, trim only with supported bounds, then place it at the verified positions and review the resulting balance.

## Verify music, not just tool settings

Compare the intended musical change and all protected qualities. Check complete requested lyrics, prohibited vocals/instruments, meaningful duration, beginnings/endings, transitions and artifacts. Exact tempo/key requests require evidence beyond submitted parameters. When adding layers, review the final render for rhythm, balance, duplicate original music and clipping.

Generation/editing may change melody, singer, accompaniment or timing outside the target. A passing timbre check does not verify melody preservation; a correct transcript does not verify the accompaniment. If protection or timing remains materially uncertain, return to correcting-sound-edits and report the real limitation rather than claiming success.
