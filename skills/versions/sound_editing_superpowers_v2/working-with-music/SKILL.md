---
name: working-with-music
description: Use when instrumental music, songs, sung lyrics, instruments, musical style, structure, tempo, key or beat placement are targets or protected content.
---

# Work with music and songs

Establish the requested musical difference and protected material: melody/notes, rhythm, harmony, instruments, lyrics, vocal identity, structure, duration and unrelated sources. “Jazz style” can permit changes that “same melody on guitar” forbids. Do not add strict note preservation to a free style change or weaken an explicit preservation requirement.

Use focused omni-lens questions (`omni-listen`) to establish audible facts. For songs, request the actual sung lyrics and distinguish lead/backing vocals from spoken speech. Exact notes, downbeats, BPM or key require suitable evidence; model descriptions and generation parameters are not measurements.

## Generation and editing

Use `selecting-audio-models` to choose the supported route and load the selected tool skill (`generation-ace-step`, `editing-ace-step`, `generation-yue2`, `editing-yue2`, `separation-ace-step`, `separation-sam`, `generation-stable-audio`, `editing-stable-audio`, `omni-music-transcribe-abc`, `dsp-yue2-match-crop`). Do not pass a song to AuK as ordinary speech.

“At 1.1 times speed” or “up two semitones” are exact Playing/DSP controls. “Make it faster jazz” is a musical intent, not automatically a fixed speed factor. For beat-synchronized additions, establish supported beat positions (`omni-beats` + focused local `omni-listen`) before arranging clips; do not substitute evenly spaced guesses for observed downbeats. Generate one isolated hit when that meets the request, trim only with supported bounds, then place it at the verified positions and review the resulting balance.

## Verify music, not just tool settings

Compare the intended musical change and all protected qualities. Check complete requested lyrics, prohibited vocals/instruments, meaningful duration, beginnings/endings, transitions and artifacts. Exact tempo/key requests require evidence beyond submitted parameters. When adding layers, review the final render for rhythm, balance, duplicate original music and clipping.

Generation/editing may change melody, singer accompaniment or timing outside the target. A passing timbre check does not verify melody preservation; a correct transcript does not verify the accompaniment. If protection or timing remains materially uncertain, return to `correcting-sound-edits` and report the real limitation rather than claiming success.
