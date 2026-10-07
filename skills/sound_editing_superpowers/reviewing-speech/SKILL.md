---
name: reviewing-speech
description: Use when deciding whether a speech candidate or final playback satisfies editing requirements and preserves the requested content or sound qualities.
---

# Review with appropriate evidence

Inputs: the original request, hard/soft criteria, candidate asset or current render, appropriate reference IDs and prior observations. An independent reviewer receives these facts, not a request to approve the editor's conclusion.

Report: **object reviewed; criteria; evidence IDs and concrete findings; hard requirements met/failed/uncertain; soft improvement and limitations; next action**. Keep instruction compliance distinct from sound quality. Omni-lens supplies observations and assessments; its verdict is evidence to interpret, not an automatic completion command.

## Match the check to the change

- Word edits and TTS: transcribe the new candidate, compare the intended spoken content, check other protected words, and listen for relevant voice, delivery or background changes. Punctuation and valid written forms of the same spoken numbers are not audible errors; changed meaning, missing words or uncertain names need investigation.
- Voice/expression/repair: compare the specific requested quality and preservation criteria against the source. Do not impose sample-exact equality on regenerated audio or silently accept audible collateral changes.
- Separation: assess every retained part relevant to the request, including residuals. A good target score says nothing about residual preservation or the eventual sum.
- Numeric playback: verify actual parameters, unchanged references and relevant duration/peak. ASR and a subjective verdict are unnecessary when no audible-content question remains.
- Arrangement: when recombination, timing or overlap changes the sound, render and assess the delivery itself. Candidate reviews alone do not establish final balance or timing.

Use focused `omni_listen`, `omni_transcribe` or `omni_review` questions with explicit criteria. Compare appropriate asset/render references. Do not treat labels, successful model calls, input transcripts or a review of an earlier version as proof of the current result.

For an uncertain assessment, identify what is unknown and seek useful independent evidence when available. A service error does not prove the audio is bad. Repeatedly judging unchanged audio until one verdict passes supplies no improvement.

Hard failures or material uncertainty prevent successful adoption/delivery. Return defects to `correcting-sound-edits`. When hard criteria hold and a soft goal improved only partly, describe that limitation; the main agent may deliver without claiming full achievement. Workers return evidence and recommendations only, never change playback or call workflow tools.
