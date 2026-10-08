# Local model engines

`EngineManager(config)` is a client of the persistent SAM, AuK, Stable Audio, ACE-Step and optional MuScriptor/MOSS HTTP services.
Start them explicitly with `./run models start`; model weights load before the
command reports readiness. Normal task/client shutdown preserves the models.
Each service runs its model in the original Conda environment and serializes
requests. Cancellation or inference timeout kills only the affected model
process; the next explicit request reloads it, without retrying failed inference.
See [service commands and lifecycle](../../docs/model-services.md).

```python
with EngineManager(config) as engines:
    separated = engines.separate(source_path, description, output_dir, seed=0)
    edited = engines.edit(source_path, instruction, output_dir, seed=0,
                          transcript=qwen_transcript)
```

Audio operations return paths to new FLOAT WAV files and metadata. MuScriptor returns note estimates and a JSON trace. The manager never writes the source, manages clips, or applies mixing gain. Output names are unique. Separation returns `target_path`, `residual_path`, `scores`, and `metadata`; editing returns `edited_path` and `metadata`.

Required configuration:

- `auk`: `python`, `repo`, `config`, `checkpoint`, `qwen_path`; required `device`; optional, `dtype` (bf16), `nfe` (32), `cfg_strength` (2.0), `timeout` (1800 seconds).
- `sam`: `python`, `repo`, `checkpoint`, `t5_path`, `judge_checkpoint`, `clap_checkpoint`; required `device`, `judge_device`; `span_checkpoint` is required when `predict_spans` is true (default). `reranking_candidates` defaults to 8 and must be an integer >= 1, excluding booleans. Optional `hf_cache` selects the Hugging Face hub cache containing the complete `roberta-base` dependency used by upstream CLAP; otherwise the environment's default cache applies. `timeout` defaults to 1800 seconds. Source/interpreter paths come from the installation record, not user repository overrides.
- `deepseek`: `api_key_env` (DEEPSEEK_API_KEY), `base_url` (https://api.deepseek.com), `model` (deepseek-chat), `timeout` (120 seconds). Credentials are read from the environment, not sent in tool arguments.

## MuScriptor excerpt analysis

`EngineManager.music_transcribe(source_path, output_dir, instruments=None)` sends
operation `transcribe` to port 18006. The source must already be the chosen audio
region, longer than zero and at most 30 seconds. Oversize inputs are rejected.
No instruction, Qwen transcription or DeepSeek prompt enhancement is required.
Optional `instruments` is a distinct nonempty list of exact official instrument
group names from `speech_agent.models.muscriptor.contracts.INSTRUMENTS`.

MuScriptor is enabled only when explicitly selected in `model_services.enabled`.
An example local configuration is:

```json
{
  "model_services": {"enabled": ["muscriptor"]},
  "muscriptor": {
    "python": "/path/to/muscriptor/bin/python",
    "checkpoint": "/path/to/muscriptor-large/model.safetensors",
    "device": "cuda:0",
    "source_revision": "7f213afecf23bd6a1b8672aa223690ee9807cefb"
  }
}
```

Use `scripts/setup_env.sh --models muscriptor --config <configuration.json>` to
record the selected interpreter and pinned source checkout. Worker bootstrap and preflight support the recorded pinned source through
`PYTHONPATH`, without requiring a global editable installation.
Captured Python 3.10.21, Conda builds and package versions are in
`dependencies/environments/muscriptor*.lock`. Reuse checks never modify the
existing environment. Then use `./run --config <configuration.json> models start
--engine muscriptor`; real validation is `models validate --engine muscriptor
--audio <music.wav> --output-dir <new-directory>` with the same configuration.

The official decoder uses 16 kHz channel-mean mono, 5-second windows, batch 1,
CFG 1, deterministic decoding, prelude forcing and strict EOS. Weights remain
FP32 with official CUDA FP16 autocast. Before loading on an explicit `cuda:N`,
the adapter also sets the current CUDA device so upstream default-device
synchronization does not create a context on an unconfigured GPU. Channel averaging may cause phase
cancellation; multichannel input discloses this. Window ties remain one note.
No tempo detection, musical quantization or note cleanup changes are applied.

Results contain `notes`, `model`, `parameters`, `warnings`, `trace_path`,
`completion_status`, `coverage_seconds`, and `time_origin="excerpt_seconds"`.
Each note has `note_id`, `pitch`, `start_seconds`, `end_seconds`, `instrument`,
`program`, `is_drum`, and `end_estimated`. All notes are estimates. Explicit
decoded offsets have `end_estimated=false`; final synthetic closures,
percussion durations and coverage-boundary clips have it set to true. Padded
tail starts are removed. Velocity, pedal and pitch bend are not predicted.
The checkpoint's local download revision is unknown and remains `null`.

Strict EOS failure returns disclosed partial observations limited to fully
completed windows, rather than complete MIDI. Missing/invalid input and loading
errors still fail the request. Cancellation reuses the generic killable worker;
completed JSON traces remain intact and the next explicit request reloads.
`omni_music_transcribe` adds the source offset exactly once and registers
immutable JSON/SMF MIDI tied to the exact sample/render and observed frame interval.
MIDI summary/query/compare use source seconds and bounded lists; MIDI is neither
imported, edited nor resynthesized. A changed audio asset needs a new analysis.
Complete model results are cached against identity, range, parameters and model
provenance; cache reuse after another turn or reopen consumes no additional engine
call. Partial generation does not register complete MIDI, and empty notes do not
prove silence. These observations provide evidence rather than a
quality verdict; model validation checks the result contract, not accuracy.
- `sam.service_url` / `auk.service_url`: loopback HTTP addresses (defaults 18002 / 18003). Optional `model_services.state_dir` selects the private service record directory; otherwise use `<installation-runtime>/model-services`. Logs live in separate per-start directories there.

AuK PE receives the supplied Qwen transcript through its ASR provider interface. No Tencent service or local ASR fallback is used. VAD boundary selection is disabled, and generation always receives the full original sample. PE's requested generation duration is retained. Pure speed, gain, and pitch requests are rejected after PE classification and must be routed to playing. PE separation requests are rejected and must use SAM.

The upstream AuK loader keeps weights in float32 despite a bf16 inference argument. This adapter converts its encoder and DiT to the configured dtype after loading, while retaining the original VAE precision. This avoids the observed 24 GB GPU out-of-memory condition without changing upstream code.

SAM uses short lowercase sound descriptions (`speech` for all speech, or `man speaking` for a specifically requested speaker), not editing commands or effect descriptions. By default it predicts spans once on the full input and generates eight candidates sequentially in FP32 with recorded seeds. Spans condition the model; they do not crop the input. Components are staged between CPU and configured GPUs, and target/residual are decoded separately to limit GPU memory. Disabling `predict_spans` removes the span checkpoint requirement, but every candidate is still scored using CLAP and Judge.

Candidate ranking follows the official weighting `5 * CLAP + JudgeOverall`; the lowest candidate index wins a tie. Target and residual are always taken from that same candidate. `scores` refers only to its target. All candidate audio, spans, seeds, scores and the selected index are retained; one multi-candidate separation request counts as one engine call. Missing dependencies or inference/scoring failures are errors, not silent downgrades.

The official judge is loaded directly from `eval/metrics/judge.py` to avoid unrelated evaluation-package imports. Judge scores are unbounded model outputs, not probabilities or an automatic acceptance threshold. Outputs are 48 kHz mono; known model tail padding is trimmed to the input frame count. Reconstruction RMSE is reported, not corrected. `doctor` verifies complete span weights/config/tokenizer/processor, the CLAP weight file and offline RoBERTa config/tokenizer/weights using the selected SAM interpreter; it does not download dependencies.

## Registration and ownership

`models/registry.py` is the explicit source for model identifiers, lazy runtime factories,
request operations, configuration fields/defaults, validation hooks and installation
requirements. Register one `ModelSpec` to make a model visible to configuration,
installation planning, service selection and JSONL worker dispatch. Importing registry
metadata does not import model libraries. `ValidationSpec` supplies a lazy real-inference hook and whether input audio is required.
`InstallationSpec` identifies the source and
Python lock entries, package/Conda lock files, import probes and CUDA device fields.

`clients.py` owns the direct Python model API, `host.py` the service queue,
`service_http.py` the HTTP endpoint,
`lifecycle.py` service ownership, and `bootstrap.py` process composition. Model-specific
runtime, contracts, prompt processing and checks live under `sam/`, `auk/`,
`stable_audio/`, `ace_step/`, `muscriptor/` and `moss_music/`. Shared output serialization lives in `output.py`.

`execution/registry.py` owns each `ToolSpec` (name, domain, schema, handler and required
model). `execution/catalogue.py` applies capability selection and descriptive text;
text resources cannot replace executable schemas. Qwen configuration, transports,
perception policy, subprocesses and OmniLens live in `perception/`.

## Validation

Run lightweight process/contract tests with `python -m pytest tests/test_engines.py` from the project root. Run the real tensor contracts with the SAM interpreter: `<sam-python> -m pytest tests/test_sam_tensor_contracts.py`. The main environment skips that module when PyTorch is absent.

`./run models validate --engine all --audio /path/input.wav --device cuda:5 --output-dir .runtime/validation/models-NEW` invokes registered real inference cases sequentially, with private ports and owned services. Omit `--engine` to select enabled models. AuK uses real Qwen transcription; PE models use live DeepSeek. Each case records finite audio/format checks, borrower reuse and owner cleanup. Existing services and prior diagnostics are preserved. See [maintained validation](../../docs/model-validation.md).

`tests/helpers/auk_diagnostic.py` remains a test-only fixture for isolated generation contracts, never an agent or smoke execution path. The private worker protocol accepts `load` for service startup and `edit` / `separate` for inference; these internal operations are not LLM tools.

## Stable Audio 3

`EngineManager.stable_audio(source_path, instruction, output_dir, operation=..., target_duration=..., strength=None, regions=None, source_description=None, seed=0)` calls worker operation `generate`. Modes are text_to_audio, audio_to_audio, inpaint, continuation. Result: audio_path and metadata. Both public tools share this implementation and one loaded Medium instance.

Configuration requires config/checkpoint/t5_path/device/pe_config; source and Python come from the installation record. Default fp16, steps=8, timeout=1800 and loopback port18004. Official generate owns resampling, padding, channel conversion, mask conditioning, sampling and decoding. The adapter supplies `(sample_rate,tensor)` and the configured maximum sample_size, then saves one complete stereo FLOAT WAV.

DeepSeek PE uses the original instruction, fixed mode/parameters and optional source description; it never listens automatically or changes numeric parameters. Its validated prompt and effective generation parameters are recorded outside AudioSample and LLM tool results; assets carry no content labels. Missing service, insufficient task information, invalid parameters or inference errors fail explicitly without a fallback model or retry.

## ACE-Step 1.5

`EngineManager.ace_step(source_path, instruction, output_dir, operation=..., **arguments)` calls the persistent `ace_step` service. Generation uses `text2music`; editing uses `cover`, `cover-nofsq`, `repaint`, `lego`, `complete`, or `flow_edit`; stem extraction uses `extract`. Reference audio is passed separately as `reference_audio_path`. The shared validator runs before budgeted inference and again in the model process. Outputs use `audio_path` and metadata, preserving official 48 kHz stereo and actual duration. See [model guide](../../docs/ace-step.md).

## MOSS music observations

`EngineManager.music_analyze(source_path, question, output_dir, reference_path=None)`
returns text, completion status, ordered input coverage, parameters and provenance.
A and optional B are each checked as nonempty and at most 30 seconds. Serving
uses the pinned official moss-audio SGLang fork and native ordered audio inputs,
BF16/TP1 without quantization or CPU offload, and no prompt enhancement. Answers
are estimates and can disagree with independent Qwen observations. See
[installation/configuration](../../docs/moss-music.md) and
[actual runtime/accuracy limitations](../../docs/music-perception-validation.md).

Runtime notes and MOSS inputs use excerpt seconds. Project MIDI timestamps already
include the selected source offset; MOSS prose timestamps remain per-input excerpt
seconds and need the corresponding offset once. Neither complete generation nor
transport validation proves musical accuracy. DSH requests neutral facts and
explains its conclusion from independent observations and numerical evidence,
disclosing partial coverage and conflicting estimates.
