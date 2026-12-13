---
name: reviewing-audio
description: Use when deciding whether an audio candidate or final playback satisfies the requested changes and preserves protected speech, sound, music, timing or quality.
---

# Review with appropriate evidence

Inputs: the original request, hard/soft criteria, candidate asset or current render, appropriate reference IDs and prior observations. An independent reviewer receives these facts, not a request to approve the editor's conclusion.

Report: **object reviewed; criteria; evidence IDs and concrete findings; hard requirements met/failed/uncertain; soft improvement and limitations; next action**. Keep instruction compliance distinct from sound quality.

## Match the check to the change

- Load the relevant `working-with-speech`, `working-with-sound-effects` or `working-with-music` method and the needed omni-lens tool skills (`omni-review`, `omni-listen`, `moss-transcribe`, `run-python`, `omni-beats`). Mixtures need checks of the edited target and every affected protected modality.
- Words/lyrics: establish actual new wording and compare it with the requested text.
- Style, expression, timbre and repair: compare the specific requested quality with the source and inspect protected content. A successful parameter or prompt does not prove a perceived change. Do not impose sample equality on regenerated audio or silently accept audible collateral changes.
- Separation: assess every retained part relevant to the request, including residuals.
- Numeric playback: verify actual parameters (`playing-inspect`), unchanged references and relevant duration/peak (`run-python`). ASR and a subjective verdict are unnecessary when no audible-content question remains.
- Arrangement: when recombination, timing or overlap changes the sound, render (`run-python` (`render_mix()`)) and assess the delivery itself. Candidate reviews alone do not establish final balance or timing.

Keep coverage explicit. A crop or one verse proves only that interval; affected boundaries and protected material outside it still need appropriate checks. Exact word/event/beat placement needs supported timing evidence, not a plausible timestamp in a model answer. Source-rate conversion or equal duration alone does not establish waveform alignment.

Hard failures or material uncertainty prevent successful adoption/delivery. Return defects to `correcting-sound-edits`. When hard criteria hold and a soft goal improved only partly, describe that limitation; the main agent may deliver without claiming full achievement. Workers return evidence and recommendations only, never change playback or call workflow tools.
