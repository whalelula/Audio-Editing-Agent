# Music perception implementation

Approved conversational plan, 2026-10-08. Base: all_modality 408fa8d.

## Global Constraints

- Work only on feat/music-perception-infra in the music-perception worktree. Preserve the old worktree and its dirty experiment documents. Replace the old review/pass/fail chain without compatibility aliases or project migrations.
- MuScriptor and MOSS-Music-8B-Instruct are analysis evidence, not quality judges. DSH explicitly selects tools and explains its conclusion using observations. No external MIDI import, MIDI editing/resynthesis, full-song structure work, new F0/chroma tools, or further ALLMs.
- MIDI is immutable derived data tied to exactly one sample_id or render_id and source-frame interval. Source seconds are authoritative; changing audio never rebinds an old MIDI. Keep complete analyses through cancellation, copying and reopening.
- New model inputs at most 30 seconds each, including both A/B inputs independently. Reject oversize without silent truncation. No PE on either model. Runtime results disclose estimates, partial generation, coverage and provenance. Real model calls consume the existing model budget; cache hits and CPU measurements do not.
- MOSS downloads MUST use hf-mirror.com with HF_ENDPOINT, tmux, resume and server network (>10GB); new dependencies use Tsinghua where available, dedicated environments. No changes to existing model environments. Local MuScriptor weights already exist.
- Prefer official OpenMOSS SGLang moss-audio fork, not upstream SGLang or a generic AutoModel loader. BF16, no quantization/CPU offload. Total new model allocation at most TWO GPUs. Single-card MOSS is conditional on real tests; if TP2 needed, MuScriptor shares the same two cards sequentially.
- User authorizes temporarily stopping ONLY AuK on GPU5, SA3 on GPU6 and ACE-Step1.5 on GPU7 for tests, restoring them afterward. Record identities and restart methods first; never terminate other workloads.
- Run meaningful behavioral tests before production changes, inspect real inference, then complete regression and independent review. Never claim model accuracy or VRAM feasibility from mocks or metadata.

## Task 1: MIDI assets and numerical evidence

Implement core data and CPU algorithms only, leaving tool registration to Task 4. Read this task and global constraints, use the existing Project/AudioRegion/TurnTransaction conventions.

Own: speech_agent/audio/midi.py (new), speech_agent/audio/project.py, speech_agent/execution/turns.py, speech_agent/perception/features.py (new), focused tests. Do not edit model runtimes, tool catalogues or prompt files.

- Project format 6, separate midi_assets index and persistent midi directory. Expose Project.add_midi(notes, *, observed, model, parameters, warnings=None, cache_key=None), Project.midi(midi_id), Project.find_midi(cache_key). Return JSON-serializable asset records with midi_id, relative notes_path/midi_path, observed (AudioRegion.observed shape), model/provenance, parameters, warnings, cache_key, summary. Project.midi returns the record including loaded notes. Atomic registration after both files are complete; no editable note state.
- Canonical notes: note_id, pitch (0..127), start_seconds/end_seconds (SOURCE seconds), instrument (stable group string), program (0..127), is_drum, end_estimated (bool). Notes are model estimates, never confidence/velocity measurements. Validate finite bounded times within observed interval. Musical drum ends use a short explicitly synthetic duration, not measured duration. No external MIDI parsing.
- Serialize unquantized SMF with 120 BPM/velocity100 clearly marked placeholders, using source seconds, no global offset. Support all possible instrument groups without accidental same-channel program collisions (MIDI ports if needed). Use existing dependencies or stdlib for this narrow exporter; do not install dependencies in shared environments.
- Expose midi_summary(asset), midi_query(asset, start_seconds=None, end_seconds=None, offset=0, limit=100), midi_compare(candidate, reference, onset_tolerance=.05, offset_tolerance=.05, offset_ratio=.2). Query pages max500, validate values, select interval-overlapping notes. Compare relative to each observed start with no inferred alignment, exact pitch, maximum one-to-one matching within tolerances; drum offsets excluded. Report source estimates, matched/unmatched notes and instrument differences, not pass/fail. Bound JSON lists, not full unbounded note lists in summaries. No automatic time stretch/transposition.
- Preserve midi_assets on transaction rollback/recovery along with audio assets. Project fork copies relative files through existing mechanism; tests must prove child works independently of parent.
- features exposes transients(data, sample_rate, *, merge_seconds=.08) and envelope(data, sample_rate, *, candidate_times=None). Input array frame x channel, phase-safe channel energy/power averaging, output times excerpt-local and finite JSON values. 16k analysis, RMS20ms/hop5ms; energy positive delta20ms with global relative floor2%, local previous400ms median times2. Spectral flux32ms Hann/hop5ms above100Hz log(1+1000*magnitude), global relative floor5%, local median+3MAD; merge80ms strongest. Handle start/end/silence explicitly. Return both candidate sets with strengths, parameters and warnings, never semantic event count.
- Envelope returns RMS curve (bounded/downsampled output with actual step disclosed), peaks and candidate-relative time-to-peak (search80ms); decay to max(peak*.1,previous400ms median*2), stop at next candidate/1s/end with censor flags. Do not call these physical attack time or RT60. Weak/rapid events and method disagreement are limitations.
- TDD tests: valid export/time preserving/cross-program channels, invalid durations, immutable indexing, multiple MIDI/source, reopen/copy/rollback, matching ambiguity, drums, pagination; silence/impulses/ringing/weak/dense/edges/antiphase features. Hand-derived expected values, no source-grep tests.
- Commit scoped work, write report with APIs, tests, concerns and commits. Integration can follow while model/environment work proceeds separately.

## Task 2: MuScriptor local analysis backend

Own new speech_agent/models/muscriptor package and its ModelSpec/client/install integration plus tests. Reuse generic ModelHost/JSONL cancellation and lazy model loading. Do not change old review chain yet.

- Fixed official code 7f213afecf23bd6a1b8672aa223690ee9807cefb at /mnt/workspace/jingchong/code/muscriptor, weights /mnt/workspace/jingchong/ckpts/pretrained/muscriptor-large/model.safetensors, existing muscriptor environment. Config records source revision and local checkpoint provenance honestly (local download revision unknown).
- ModelSpec operation transcribe, prompt_enhancement=False, port18006; typed EngineManager.music_transcribe(source_path, output_dir, instruments=None), no instruction or Qwen/DeepSeek prerequisite. source_path is already materialized chosen region. Output notes in EXCERPT seconds plus model/parameters/warnings/completion status; tools add source offset exactly once.
- Read official events and generator: 16k mono channel mean, 5s windows, batch1, cfg1, prelude forcing; strict no_eos_is_ok=False. Record phase cancellation warning. Filter padded-tail note starts, clip ends with disclosure. Preserve tie notes between windows. Instrument controls use official stable allowed enum. Closed synthetic final notes marked estimated; velocity/pedal/bend not predicted.
- Register source/environment/assets checks and reproducible command configuration, but do not enable all new models implicitly when enabled list omitted. Update callers that assume every engine generates audio. Runtime imports stay lazy. Add meaningful contract/cancel/load tests.

## Task 3: MOSS SGLang runtime and installation

Implement after controller determines viable single/dual card configuration. Own new speech_agent/models/moss_music package, SGLang child lifecycle and its ModelSpec/client/install integration with tests.

- Fixed MOSS repo ad107c7ddaa06de168a0dfbc18d3e1e6a40c0e5e, HF revision fce7f8304e96cc2d3398b8106456cbb2ecec3139, SGLang c28a945853c7fee357f55d976b8abce51874bd94. Dedicated environment and local checkpoint paths; offline serving after mirror download.
- ModelSpec analyze, no PE, port18007 wrapper with internal loopback SGLang port configurable (default28007). Existing ModelHost worker owns subprocess group so cancel/timeout unloads owned inference and next request recovers. No orphan servers or interference with existing service URLs. Respect budget and single request ownership.
- EngineManager.music_analyze(source_path, question, output_dir, reference_path=None). Native audio A/B inputs in fixed order, never concatenate with silence. Official template/time markers, fixed factual question guidance, greedy max_new_tokens1024, context4096, maxrunning1. No semantic verdict. Return answer, coverage inputs, provenance, generation completion/reason; length truncation is partial.
- BF16 lower-memory configuration selected from actual tests: bounded KV pool4096, CUDA Graph disabled, conv_chunksize1 preserving 400-mel-frame encoder chunks. Source/model paths and revisions in installation records; HF_ENDPOINT mirror, no implicit downloads. Validate max input30s before service, reject malformed/oversize output/input, avoid secret leakage.
- Single GPU if verified. If TP2 is required, implement deterministic mutual exclusion/unloading with MuScriptor within total TWO cards, including cancellation and queued calls. No hidden model routing. Reuse existing owned service lifecycle rather than general eviction framework.
- Test service start/readiness/death/timeout/cancel/reuse/output semantics and multi-audio order with local controlled HTTP process; real service tests supplied by controller. Installation must be reproducible using pinned dependency/source records.

## Task 4: Tools, scoped observations and remove old judge

Integrate Tasks1-3 in Python tool catalogue/service handlers, native dsh plugins, config profiles, prompt resources, task context and completion reports, and associated tests.

- Add omni_music_transcribe, omni_music_analyze; dsp_midi_summary, dsp_midi_query, dsp_midi_compare; dsp_transients, dsp_envelope. Inputs IDs/ranges only, no agent arbitrary file paths. Reuse OmniLens and AudioRegion resolution. Native and Python schemas agree. Preserve explicit tool selection.
- Cache transcription/music analysis by source identity, selected frames, model revision/config and request parameters/question; real misses consume model budget once, hits/DSP consume no engine budget. Register only fully completed MIDI; model partial output may be an explicitly partial observation. Apply source offset once. Persist observations referencing MIDI rather than dumping notes.
- omni_compare replaces omni_review: require A/B identities and a neutral question, observe each independently with Qwen.listen and return independent records/coverage/uncertainty. No combined perceptual judge or global pass/fail. Keep existing general listen, speech transcribe, measures and beats.
- Remove old review methods, parsers, statuses, review_id/reviews/last-review report dependencies, prompts, native tools and fixtures in the whole runtime chain. Keep unrelated SAM internal scoring if needed by SAM; no legacy API aliases. Replace task completion with optional evidence_ids validated against registered observations; DSH writes evidence-based conclusion, no new automatic quality gate.
- Expose MIDI summaries/available observations in task context. DSP source-time mapping correct; measure-only tasks need not render audio. Music tools should not depend on Qwen health or PE credentials. Config defaults explicitly enable only intended services, targeted profiles make availability honest.
- Meaningful integration tests through real handlers: source/render/range limits, budget/cache, fork/reopen/cancel, multi-audio order, tool schema delivery and no judge status semantics; finish uses valid evidence refs. Existing unrelated behavior remains passing under new interfaces.

## Task 5: Guidance and final validation

Update model/runtime docs, plugin instructions and sound-editing skills to request facts first, combine independent evidence, disclose conflicting estimates, distinguish MIDI notes/transient candidates from real acoustic counts. No count truth injected into blind model questions.

- Real MuScriptor tests: clean music and >=5s boundary-crossing audio with saved JSON/MIDI; source excerpt offset, cache, cancel and reload. Report accuracy/known errors rather than universal correctness.
- Real MOSS tests: 5s/15s/29.9s plus A/B29.9+29.9, cold/warm10 repeats, bounded output, cancel/timeout/restart. Record process GPU peak, software allocations, duration, exact config. Single-card success only if no OOM, complete requested inference, and ~1GiB headroom. If no, use verified TP2. Restore named temporarily paused services and verify health.
- Numeric tests and blinded end-to-end comparison: identical pair, deleted notes, shifted pitch, prior original~28 knocks versus output4. DSH must not call obvious missing events preserved; disclose counts as estimates and provenance.
- Run full pytest, native typecheck/build and install/config checks appropriate to changes; independently review complete branch. Fix blocking findings and document honest limitations. Preserve plan and validation docs, remove only this plan's temporary SDD records at final clean finish if no longer needed. Do not merge/push without a request.

## Task 6: Controller environment and GPU experiments (independent)

Prepare mirror download in tmux and isolated MOSS code/environment while code implementers work. Record exact service restart information privately before releasing authorized GPUs. Use disposable .runtime experiments to verify SGLang TP1 feasibility, hand facts/config to Task3, run final product paths after integration, restore services. Do not commit credentials or machine-specific private configs.
