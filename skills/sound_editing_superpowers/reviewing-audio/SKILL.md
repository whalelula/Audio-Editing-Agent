---
name: reviewing-audio
description: Use when deciding whether an audio candidate or final playback satisfies the requested changes and preserves protected speech, sound, music, timing or quality.
---

# Review with appropriate evidence

Inputs: the original request, hard/soft criteria, candidate asset or current render, appropriate reference IDs and prior observations. An independent reviewer receives these facts, not a request to approve the editor's conclusion.

Report: **object reviewed; criteria; evidence IDs and concrete findings; hard requirements met/failed/uncertain; soft improvement and limitations; next action**. Keep instruction compliance distinct from sound quality. Omni-lens supplies observations, estimates and measurements. DSH explains its own conclusion from registered evidence; no tool returns a task-success verdict or imposes an automatic quality gate.

## Match the check to the change

- Load the relevant working-with-speech, working-with-sound-effects or working-with-music method for task-specific checks. Mixtures need checks of the edited target and every affected protected modality.
- Words/lyrics: establish actual new wording and compare it with the requested text. A caption, input transcript or instrumental detection does not prove sung lyrics. Valid spelling/punctuation variants need not be audible errors; missing or changed words need investigation.
- Style, expression, timbre and repair: compare the specific requested quality with the source and inspect protected content. A successful parameter or prompt does not prove a perceived change. Do not impose sample equality on regenerated audio or silently accept audible collateral changes.
- Separation: assess every retained part relevant to the request, including residuals. A good target score says nothing about residual preservation or the eventual sum.
- Numeric playback: verify actual parameters, unchanged references and relevant duration/peak. ASR and a subjective description are unnecessary when no audible-content question remains.
- Arrangement: when recombination, timing or overlap changes the sound, render and assess the delivery itself. Candidate reviews alone do not establish final balance or timing.

Use focused neutral omni-lens questions about the observable properties needed by the criteria and suitable asset/render references. For transferred content, destination and donor support different checks; one comparison cannot silently stand in for both. For a later turn, compare relative changes against the accepted prior playback, not only the original recording. Do not treat labels, tool success or a review of an earlier version as proof of the current result.

Keep coverage explicit. A crop or one verse proves only that interval; affected boundaries and protected material outside it still need appropriate checks. Exact word/event/beat placement needs supported timing evidence, not a plausible timestamp in a model answer. Source-rate conversion or equal duration alone does not establish waveform alignment. Read numeric measurements directly; model prose can misstate their units.

For a comparison, obtain facts for A and B independently with the same question before explaining differences. Do not tell the model which events were removed, what count is expected, or what change it should confirm. `omni_compare` supplies separate Qwen observations; MOSS ordered A/B observations and numerical MIDI/transient comparisons can add independent evidence. Disclose disagreement between methods and between repeated descriptions. Do not claim preservation when supported comparisons show missing events merely because a broad description sounds similar.

Use `dsp_midi_compare` only to compare estimated notes with explicit onset/offset tolerances and each interval's relative start. It does not align, transpose or time-stretch inputs, and low matches can reflect transcription/timing error. Check pitch, note timing, coverage, instrument labels and `end_estimated` separately; instrument names and counts can be wrong. Transient candidates do not establish semantic event counts or one-to-one correspondence. Identical audio can support waveform equality, while equivalent uncertain model descriptions alone cannot.

For an uncertain assessment, identify what is unknown and seek useful independent evidence when available. A service error does not prove the audio is bad. Repeatedly asking about unchanged audio until one answer agrees supplies no improvement.

Hard failures or material uncertainty prevent successful adoption/delivery. Return defects to `correcting-sound-edits`. When hard criteria hold and a soft goal improved only partly, describe that limitation; the main agent may deliver without claiming full achievement. Workers return evidence and recommendations only, never change playback or call workflow tools.
