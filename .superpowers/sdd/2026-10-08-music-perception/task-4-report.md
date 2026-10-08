# Task 4 implementation and verification

## Completion criteria

Registered-ID-only public tools; sample-frame-accurate ranges and at most 30 seconds per new model input; immutable complete MIDI, explicit partial observations, ordered independent A/B evidence; cache keys tied to source identity/range/model configuration/revisions/request; existing engine budget once per new-model miss, zero engine budget for cache hits and CPU DSP; evidence discoverable after reopening/cancellation/fork; no public perceptual judge chain; explicit optional evidence completion without requiring render; honest tool/service profiles and native schema delivery; unrelated behavior passing.

## Public APIs

- `omni_music_transcribe(sample_id | render_id, start_seconds?, end_seconds?, instruments?)`. Instruments use exact pinned MuScriptor names. Complete output contains `observation_id`, `midi_id`, bounded `summary`, source-time `observed`, coverage, parameters, provenance and warnings; no inline notes. Partial output discloses completion/coverage/count and never registers MIDI or becomes a complete cache hit.
- `omni_music_analyze(question, sample_id | render_id, start_seconds?, end_seconds?, reference_sample_id | reference_render_id?, reference_start_seconds?, reference_end_seconds?)`. Ordered native A/B are retained. Each input contains source interval/coverage and explicit original local time origin plus `source_offset_seconds`; raw answer timestamps remain `input_excerpt_seconds`, so source offset is applied once when interpreting prose.
- `omni_compare(question, sample_id | render_id, reference_sample_id | reference_render_id, start_seconds?, end_seconds?, reference_start_seconds?, reference_end_seconds?)`. A is the primary input and B the explicit reference input, each independently passed to `listen`. Returns independent records/coverage/uncertainty and a registered combination containing `observation_ids`. Both IDs required; no combined judge, grade or task-success status.
- `dsp_midi_summary(midi_id)`; `dsp_midi_query(midi_id, start_seconds?, end_seconds?, offset=0, limit=100)` with limit <=500; `dsp_midi_compare(candidate_midi_id, reference_midi_id, onset_tolerance=.05, offset_tolerance=.05, offset_ratio=.2)`. Comparison registers evidence; summary/query access immutable registered assets and do not consume engine budget.
- `dsp_transients(sample_id | render_id, start_seconds?, end_seconds?, merge_seconds=.08)`; `dsp_envelope(sample_id | render_id, start_seconds?, end_seconds?, candidate_times?)`. Agent-supplied candidates use source seconds; all absolute output time fields are remapped once, never duration fields.
- `workflow_finish(render_id?, summary='Task completed', evidence_ids?)`. Optional distinct registered observation IDs (maximum100), including prior-turn/forked observations; unknown IDs rejected. Report contains concise `evidence_ids`/`evidence` and DSH summary, no last-review dependency. Analysis-only finish needs no render. Existing stale-export protection and explicit finish semantics remain.

## Persistence, availability and removed behavior

`TurnContext.available_observations()` resolves durable turn contexts and active memory. `task_facts` carries bounded available observation references and MIDI summaries (last30 records of each), never note inventories/large DSP curves. Fully registered MIDI can restore a missing observation cache entry via `Project.find_midi`; complete evidence survives cancellation and SessionStore copying. No new archive format.

Cache includes A/B identity, selected frame bounds/source frames/sample rate, effective model options, pinned official source/weight revisions, file size/mtime checkpoint signatures, actual instruments or normalized question, and adapter revision. Volatile excerpt paths/client logs/deadlines/ports do not participate. No weight hashing. New model misses use `consume_engine_call`; old Qwen budget semantics remain unchanged by controller ruling. Partial generation never receives success caching.

Removed `omni_review`, OmniLens/Qwen/process review methods, `_Verdict` parser/summary/reference pairing, Qwen JSON judge transport/repair, worker operation, review state/IDs/report dependencies, configured tool names and old judge fixtures. Unrelated SAM internal target scoring remains. Surviving source/render/listen/transcribe/measure/beats/playlist/turn/generation tests now use observation semantics. Native bridge already forwards the Python JSON Schema verbatim; no duplicate TypeScript schemas or aliases were introduced.

`music-perception.json` explicitly enables only muscriptor/moss_music and excludes Qwen/generation tools. `all-audio.json` includes selectable music tool names filtered by enabled services. Default service list remains the existing four intended generative services. Music-only doctor checks omit unused Qwen/PE credentials and connection health.

## TDD and checks

Initial `tests/test_music_tools.py` handler suite: 7 expected failures (new public tools absent), then 7 passed after integration. Additional expected red checks established checkpoint mutation invalidation, profile existence, unused doctor dependencies, complete MIDI observation-cache recovery, and schema identity requirements; each passed after the corresponding fix. GPU inference is intentionally not simulated as accuracy validation; dependency fixtures isolate model output only while real handlers/project/audio crops/persistence/budget/schema/completion execute.

Latest focused commands/results before runtime recovery:

- Main Python `-m pytest tests/test_music_tools.py tests/test_omni_lens.py tests/test_qwen_router.py tests/test_omni_perception.py tests/test_perception.py tests/test_perception_process.py -q`: **77 passed**, two baseline dependency deprecations.
- Main Python `-m pytest tests/test_music_tools.py tests/test_tts.py tests/test_service.py tests/test_chat.py tests/test_turn_service.py -q`: **76 passed**, two baseline dependency deprecations.
- Earlier migrated production/client coverage: **160 passed** in focused selection.
- `git diff --check`: passed.

Runtime-dependent checks were attempted before the controller detected externally deleted sibling worktree:

- Main Python `-m pytest -q` initially: **133 failed, 892 passed, 1 skipped**. This was an intermediate interface migration run, not final verification. Failures included old judge callers/assertions subsequently replaced, new DSP catalogue expectations subsequently updated, and native/FFmpeg failures from deleted sibling runtime. Complete output `/tmp/task4-suite.log` includes every failure name.
- Tools Node `dsh_plugins/build.mjs .runtime/packages/dsh-0.2.0-rc.2`: failed `Cannot find module 'esbuild'`.
- Tools Node `dsh_plugins/typecheck.mjs .runtime/packages/dsh-0.2.0-rc.2`: failed `Cannot find module 'typescript'`.
- Broken own-worktree DSH symlink targets deleted `.worktrees/audio-agent-structure/.runtime/packages/dsh-0.2.0-rc.2/node_modules`; installation FFmpeg pointer also targets deleted `.worktrees/audio-agent-structure/.runtime/tools/ffmpeg-7.0.2-amd64-static/ffmpeg`. Controller owns runtime recovery; this agent did not install/modify environments or resources.

Native delivery tests now cover explicit muscriptor/moss_music service-only selection as well as the existing speech/generation variants and exact schema equality. Final native/full results and commits will be appended after controller restores runtime.

## Concerns and scope

No GPU/service/resource changes from this task. Real inference/VRAM/quality validation belongs to controller and predecessor task reports. Cache signatures detect ordinary checkpoint replacements; they are not cryptographic proof against deliberately preserving file metadata. Historical public documentation/full skill guidance is Task5 scope. Runtime recovery is an external verification dependency, not a production interface issue.

## Final implementation checkpoint

Implementation commit: **dbf358c** — `Integrate scoped music evidence tools and remove perceptual judge` (44 scoped files). Report is committed separately because it records the implementation commit.

Final executable focused verification, after all implementation fixes:

```text
/mnt/workspace/jingchong/miniconda3/envs/speech-editing-agent/bin/python -m pytest tests/test_music_tools.py tests/test_omni_lens.py tests/test_tts.py tests/test_ace_tools.py tests/test_stable_tools.py tests/test_completion_contract.py tests/test_task_completion.py tests/test_perception.py tests/test_perception_process.py tests/test_qwen_router.py tests/test_plugin_configuration.py tests/test_plugin_boundaries.py tests/test_turn_service.py tests/test_service.py tests/test_chat.py tests/test_playlist.py tests/test_music_midi.py tests/test_music_features.py tests/test_registries.py -q
270 passed, 2 warnings in 11.22s
```

Output: `/tmp/task4-final-focus.log`. Two warnings are the established FastAPI/Starlette dependency deprecations. New music integration module alone contains **18 passing behavioral tests**. Final `git diff --check` and staged diff check passed. Independent A/B labels are also persisted before returning each record, so they remain available after reopen or a subsequent B failure. Source offsets/model time origin survive concise task facts and completion references.

**Status: implementation complete with verification concerns.** Native build/typecheck/exact wire delivery and final full-suite verification remain dependent on controller restoration of the externally deleted runtime. Controller explicitly requested holding those runs until restored paths are provided; no runtime/environment changes were made by this agent, and no full-suite/build success is claimed. Controller can resume this agent for native/full validation and any resulting scoped fixes. Earlier whole-suite failures are reported above and preserved in `/tmp/task4-suite.log`; the final focused selection has no failures.

## Runtime restoration and final verification follow-up

Controller restored the runtime independently; no environment/resource changes were performed by this agent. Own-worktree native plugin output was built against the restored stable dependencies.

```text
/mnt/workspace/jingchong/miniconda3/envs/speech-editing-agent-tools/bin/node dsh_plugins/build.mjs .runtime/packages/dsh-0.2.0-rc.2
exit 0

/mnt/workspace/jingchong/miniconda3/envs/speech-editing-agent-tools/bin/node dsh_plugins/typecheck.mjs .runtime/packages/dsh-0.2.0-rc.2
exit 0

/mnt/workspace/jingchong/miniconda3/envs/speech-editing-agent/bin/python -m pytest -q
1 failed, 1020 passed, 1 skipped, 2 warnings in 351.82s
```

Full output: `/tmp/task4-restored-full.log`. The only failure was `tests/test_omni_startup.py::test_chat_each_turn_starts_without_analysis`: the migrated fake conversation explicitly called `omni_listen` once in turn1, but still required **all historical listening calls to be absent** on entering turn2. Reproducing that exact test failed identically. This was a stale fixture assertion after review-to-observation migration, not a production startup failure. The assertion now checks that calls at each turn boundary equal previous explicitly completed turns; any extra automatic analysis still fails. It also checks exactly one additional listening call per explicitly executed turn. **Only the test changed; no production source changed after the whole-suite run.**

```text
/mnt/workspace/jingchong/miniconda3/envs/speech-editing-agent/bin/python -m pytest tests/test_omni_startup.py tests/test_chat.py tests/test_turn_service.py -q
23 passed, 2 warnings in 3.52s
```

Follow-up output: `/tmp/task4-restored-fixture.log`. Native tool-description delivery, including the explicit muscriptor/moss_music-only selection, exact forwarded Python schemas and removal of old judge tools, passed in the complete run; there were no other failures. Build/typecheck concerns are resolved. The one restored full-suite run is reported accurately above, with its sole failing fixture repaired and retested; it is **not** described as an all-green full-suite command. No repeat of the entire suite was made, following controller's once-only whole-suite instruction and because production remained unchanged. `git diff --check` passed.

Task4 implementation and required verification are now handled. Independent review and later full guidance/docs remain controller/Task5 scope. Follow-up commit records this fixture correction and verification evidence; implementation remains `dbf358c`, prior report `6610205`.
