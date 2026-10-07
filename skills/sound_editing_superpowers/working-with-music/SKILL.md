---
name: working-with-music
description: Use when instrumental music, songs, sung lyrics, instruments, musical style, structure, tempo, key or beat placement are targets or protected content.
---

# Work with music and songs

Establish the requested musical difference and protected material: melody/notes, rhythm, harmony, instruments, lyrics, vocal identity, structure, duration and unrelated sources. “Jazz style” can permit changes that “same melody on guitar” forbids. Do not add strict note preservation to a free style change or weaken an explicit preservation requirement.

Use focused omni-lens questions to establish audible facts. For songs, request the actual sung lyrics and distinguish lead/backing vocals from spoken speech. A spoken transcript may omit singing; instrumental/voice labels do not prove lyrics. Exact notes, downbeats, BPM or key require suitable evidence; model descriptions and generation parameters are not measurements.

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
