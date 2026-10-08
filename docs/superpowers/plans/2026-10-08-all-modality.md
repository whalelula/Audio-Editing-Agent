# All-modality implementation plan

Spec: user-approved conversational plan, 2026-10-08.

Goal: one default agent handles speech, environmental sound/effects, music and their mixtures using cooperating skills and existing model services. Extend perception only for demonstrated information gaps.

## Constraints

- Branch `all_modality`, based on `2a67f6d`, isolated worktree; local commits, no automatic push.
- Twelve skills: eight shared methods, three modality specialists, one model selector. No hard-coded routing pipeline or new completion gate.
- Shared skill bundle for default/all-audio/speech; speech remains a restricted tool profile. Remove the legacy audio skill and renamed speech-only method entrypoints.
- Respect actual enabled tool contracts, output meanings and duration limits. Pure music defaults to ACE-Step only when competing operations are equally suitable, not as a quality claim.
- Retain plan-before-mutation, hard/soft criteria, evidence-driven single-candidate/correction policy, immutable assets, main-agent playback/finish authority and no human questions during audio runs.
- Reuse running SAM/AuK/Stable/ACE instances and existing environments; machine-specific service paths belong in private configuration.
- Core audio tasks must succeed; challenge failures remain failures, separately reported. A model's success or reviewer pass alone does not establish task success.

## Review focus

Mixed-source preservation and residual recombination; songs vs spoken speech; overlapping model capabilities and parameter semantics; local evidence mistaken for full coverage; repeated edits/multiple inputs with stale identities, bounds or playback effects.

## Task 1: Unified skills and configuration

- [x] Record old-skill behavioral baseline and watch native loading/configuration tests fail for the new bundle.
- [x] Generalize analyzing/preparing/reviewing methods, retain the five shared methods, add selecting-audio-models and working-with-speech/sound-effects/music.
- [x] Activate the bundle and tools through default/all-audio; retain speech tool restriction and remove legacy entrypoints.
- [x] Validate native discovery/selective loading, worker access, recovery, behavioral scenarios; update documentation and commit.

## Task 2: Real evidence and necessary perception extensions

- [x] Run existing tools against representative tasks, retain decisions and actual failures.
- [x] For demonstrated gaps only: read-only region observation; objective measurements reusing existing calculations; word alignment using local Qwen3 ForcedAligner; beat/downbeat detection using local Beat This; event localization using SAM's existing predictor.
- [x] Add a failing regression before each required interface change; verify original-object timestamps, independent reference bounds, full vs range cache identity, recorded coverage and no project mutation.
- [x] Test each extension with the triggering recording. Do not equate a new output field with proven perceptual accuracy or expand generation contracts to hide a failure.

## Task 3: Acceptance and delivery

- [x] Core editing cases from MMAE: 69e897fecb139bd822d0f093 (Spain→Canada), 69e897fbf1844435bec75ed6 (emphasis cold), 69e897fbf1844435bec75f27 (metallic knocking), 69e89812f1844435bec7d4f9 (jazz piano), 69e897fbf1844435bec75ed7 (voice/background balance), 69e898073a050f39ac560801 (ocean background), 69e897fbf1844435bec75f31 (two-input music/cheers transfer), 69e897fc1e675a73b8e1a470 (two-turn speed/denoise).
- [x] Core generation: exact meeting sentence; 10 s gentle rain on leaves without speech/music; 15 s calm solo piano without voice/other instruments; 30 s gentle acoustic pop with four exact supplied lyric lines. Independently account for actual generation AND editing coverage of all three models.
- [x] Challenges: 69e897fbf1844435bec75f13 (downbeats), 69e897fff1844435bec79573 (same melody/new instrument), 69e897fc1e675a73b8e1a466 (speakers/repeated words/beeps), 69e897fbf1844435bec75f1b (localized two-turn edit).
- [x] Use official CLI/session APIs; dual input maps audio1 to original and audio2 to reference; true multi-turn retains one ActiveSession and its accepted Playlist. Preserve original dataset instructions and do not supply hidden rubric answers to the agent.
- [x] Retain independent project/session directories and all attempts, assets, clips, playlists, evidence and exports. Distinguish method compliance, task success and known capability limitations.
- [x] Run full regression and one independent branch review; correct substantive findings with regression evidence; document results and commit locally.

## Completion evidence

Results: [all-modality validation](../../all-modality-validation.md). Twelve core cases reported completion; subsequent user listening found that the knocking case changed event count despite a passing Qwen review, so the all-core-success acceptance claim is withdrawn. Four challenges were attempted and reported separately, including two failed tasks and one completed arrangement with unresolved meter ambiguity. Perception additions were limited to demonstrated region/numeric/beat needs; word alignment and SAM event localization remain optional candidates, not implemented promises. Regression at implementation completion: 919 passed, 1 skipped, 2 existing warnings. Independent review cancellation finding fixed and reverified. The knocking review failure remains unresolved; see the validation correction.
