---
name: selecting-audio-models
description: Use when choosing generation, editing or separation tools, resolving overlapping model capabilities, or dividing a mixed speech, sound and music request into supported operations.
---

# Select an operation for the intended result

Identify the target, requested operation, protected sources, source/reference roles and required controls. Use actual evidence and current tool definitions; filenames and dataset modality labels do not establish content. Only enabled tools are callable. Return a concise choice with its reason, output meaning, protection strategy and unresolved evidence needs, and load the chosen tool skill before calling it.

| Need                                                                          | Suitable route                                                                                                                                                                |
| ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Spoken text, voice, accent, emotion or supported speech repair                | AuK (`generation-auk` / `editing-auk`); load `working-with-speech`.                                                                                                           |
| Environmental sound, effects, material/timbre changes or sound/music ambience | Stable Audio (`generation-stable-audio` / `editing-stable-audio`); load `working-with-sound-effects`.                                                                         |
| Songs, sung lyrics, musical style, instruments or structured musical controls | ACE-Step (`generation-ace-step` / `editing-ace-step`) or YuE2 (`generation-yue2` / `editing-yue2`); load `working-with-music`. |
| Lead-sheet ABC transcription (Vocal/Ins melodies, chords, key, meter, tempo)  | SheetSage2 (`omni-music-transcribe-abc`).                                                                                                                                     |
| Pure instrumental music with equally suitable operations and constraints      | Prefer YuE2 as this project's default, not a proven quality ranking.                                                                                                          |
| Extract or remove a described source while retaining the rest                 | SAM (`separation-sam`) returns target and residual. ACE extraction (`separation-ace-step`) returns only the requested musical part; choose it only when that output suffices. |
| Exact playback gain, rate, pitch, position or bounds                          | Playing; DSP (`dsp-apply`) only when a processed reusable asset/model input is needed. No generative model by default.                                                        |

## Check suitability before the default

- Choose **YuE2** when white-box symbolic ABC planning/editing (`cot="full"` or `"melody"`), melody-preserving covers, score-based reharmonization, or SheetSage2-conditioned song rearrangement is appropriate. Choose **ACE-Step** when explicit 10–600s duration targets, repaint/lego/complete/flow_edit/cover editing, reference audio style transfer, or explicit lyrics/BPM/key/meter controls apply (`generation-ace-step` / `editing-ace-step`).
- ACE generation requires at least 10 seconds; this minimum does **not** apply to its editing modes (`editing-ace-step`). Stable Audio supports shorter generation and at most 380 seconds; ACE supports up to 600 seconds. Do not silently change duration or synthesize extra audio merely to fit a preferred model.
- Explicit lyrics, singing language, BPM, key, meter or musical references favor supported ACE modes. Passing these parameters is not proof that the audio satisfies them. AuK's current tools handle spoken speech, not sung lyric editing; Stable Audio does not control exact lyrics.
- Stable supports multiple inpaint intervals and tail continuation. ACE repaint supports one interval and musical extension before/after the source; complete fills musical parts, not the timeline. Compare the actual requested operation, not similar mode names.
- Preserve each model's parameter meanings: larger Stable transformation strength increases change, whereas ACE cover strength increases source influence. Never transfer a numeric setting merely because both fields are named strength.
- Missing capabilities or service errors do not justify an unrelated substitute. Respect explicit user model choices when supported; otherwise state the conflict.

For mixtures, select by the **part being changed**, then check every protected modality. Isolation is justified by preservation or target-selection needs, not required for every mixture. Keep unchanged parts when possible; adding a new independent layer can avoid regenerating the original. Load all relevant modality methods for the target and protected sources.

Begin with one justified candidate. A different suitable model is a possible correction only when evidence identifies a problem or a meaningful comparison. Do not run both overlapping models by default or rank their quality without evidence. No model guarantees unchanged words, voices, melody, background or samples outside an edited region; verification and explicit uncertainty remain necessary.
