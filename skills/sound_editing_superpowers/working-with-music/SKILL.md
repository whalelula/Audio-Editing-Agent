---
name: working-with-music
description: Use when instrumental music, songs, sung lyrics, instruments, musical style, structure, tempo, key or beat placement are targets or protected content.
---

# Work with music and songs

Establish the requested musical difference and protected material: melody/notes, rhythm, harmony, instruments, lyrics, vocal identity, structure, duration and unrelated sources. “Jazz style” can permit changes that “same melody on guitar” forbids. Do not add strict note preservation to a free style change or weaken an explicit preservation requirement.

Apply the neutral observation and comparison method from analyzing-audio and reviewing-audio. For songs, establish the actual sung lyrics and distinguish lead/backing vocals from spoken speech. Use evidence suited to the requested musical property: transcription for words or notes, timing estimates for rhythm, and listening for relevant audible qualities. Interpret each result within the method's limitations.

## Estimated notes and musical evidence

When enabled, use `omni_music_transcribe` for MuScriptor estimated notes/instrument groups and `omni_music_analyze` for MOSS musical observations. Each A or B input independently must be at most 30 seconds. Select source ranges explicitly; these tools reject longer inputs instead of silently truncating. `completion_status`, covered bounds and provenance must accompany the findings. Partial transcription produces no complete registered MIDI; empty notes can reflect a model miss.

A complete transcription registers immutable MIDI bound to its source and selected interval. Use `dsp_midi_summary` for an overview, `dsp_midi_query` for relevant notes and `dsp_midi_compare` for two transcriptions. These assets support analysis; MIDI import, editing and resynthesis are unavailable. Analyze changed audio separately; cached results remain evidence about the original input.

Interpret estimated notes and their differences alongside relevant audio evidence. For MIDI comparisons, check the selected ranges, time alignment, tolerances and uncertainty flags in the tool description and result. Explain whether a difference supports the musical conclusion or remains ambiguous because of transcription error. Use `dsp_transients` and `dsp_envelope` when timing or waveform shape can help resolve the question.

Returned MIDI, beat and DSP times already use source seconds. Add no offset to them. MOSS prose timestamps remain local to each input excerpt; translate them with that input's `source_offset_seconds` exactly once if reporting source time. Map source positions through clip offset, playback rate and Playlist position only when arranging playback. A local excerpt does not establish full-song structure or preservation outside its coverage.

Apply the shared evidence rules to disagreements between musical observations, transcriptions and measurements; report unresolved differences that affect the requested conclusion.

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

Use Playing/DSP for explicit numeric speed or pitch changes. Interpret subjective musical requests in context without inventing numeric targets. For beat-synchronized additions, establish supported beat positions before arranging clips.

When available, `omni_beats` returns BeatThis beat/downbeat estimates on the source timeline. Check ambiguous timing with relevant audio evidence. Map supported source positions through each clip's offset, position and playback rate before arranging synchronized layers, then review the resulting rhythm and balance.

## Verify music, not just tool settings

Compare the intended musical change and all protected qualities. Check complete requested lyrics, prohibited vocals/instruments, meaningful duration, beginnings/endings, transitions and artifacts. Exact tempo/key requests require evidence beyond submitted parameters. When adding layers, review the final render for rhythm, balance, duplicate original music and clipping.

Generation/editing may change melody, singer, accompaniment or timing outside the target. A passing timbre check does not verify melody preservation; a correct transcript does not verify the accompaniment. If protection or timing remains materially uncertain, return to correcting-sound-edits and report the real limitation rather than claiming success.
