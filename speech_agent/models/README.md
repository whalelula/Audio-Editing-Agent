# Local model engines

`EngineManager(config)` is a client of the enabled model services, including SAM, AuK and MOSS Transcribe.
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

Audio operations return paths to new FLOAT WAV files and metadata. The manager never writes the source, manages clips, or applies mixing gain. Output names are unique. Separation returns `target_path`, `residual_path`, `scores`, and `metadata`; editing returns `edited_path` and `metadata`.

Required configuration:

- `auk`: `python`, `repo`, `config`, `checkpoint`, `qwen_path`; required `device`; optional, `dtype` (bf16), `nfe` (32), `cfg_strength` (2.0), `timeout` (1800 seconds).
- `sam`: `python`, `repo`, `checkpoint`, `t5_path`, `judge_checkpoint`, `clap_checkpoint`; required `device`, `judge_device`; `span_checkpoint` is required when `predict_spans` is true (default). `reranking_candidates` defaults to 8 and must be an integer >= 1, excluding booleans. Optional `hf_cache` selects the Hugging Face hub cache containing the complete `roberta-base` dependency used by upstream CLAP; otherwise the environment's default cache applies. `timeout` defaults to 1800 seconds. Source/interpreter paths come from the installation record, not user repository overrides.
- `deepseek`: `api_key_env` (DEEPSEEK_API_KEY), `base_url` (https://api.deepseek.com), `model`, `timeout`. Credentials are read from the environment, not sent in tool arguments.

- `sam.service_url` / `auk.service_url`: loopback HTTP addresses (defaults 18002 / 18003). Optional `model_services.state_dir` selects the private service record directory; otherwise use `<installation-runtime>/model-services`. Logs live in separate per-start directories there.

AuK PE receives a supplied transcript through its ASR provider interface. In the DeepSeek loop, the worker obtains a MOSS-Transcribe-Diarize transcript of the exact source or voice reference. No Tencent service or local ASR fallback is used. VAD boundary selection is disabled, and generation always receives the full original sample. PE's requested generation duration is retained. Pure speed, gain, and pitch requests are rejected after PE classification and use clip properties through `run_python`. PE separation requests are rejected and must use SAM.

The upstream AuK loader keeps weights in float32 despite a bf16 inference argument. This adapter converts its encoder and DiT to the configured dtype after loading, while retaining the original VAE precision. 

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
and `moss_transcribe/`, among others. Shared output serialization lives in `output.py`.

`execution/registry.py` owns each `ToolSpec` (name, domain, schema, handler and required
model). `execution/catalogue.py` applies capability selection and descriptive text;
text resources cannot replace executable schemas. Qwen configuration, transports,
perception policy, audio source resolution, and waveform features live in `perception/`. Listener Expert review is implemented in [the perception module](../perception/expert_review.py).

## Validation

Run lightweight process/contract tests with `python -m pytest tests/test_engines.py` from the project root. Run the real tensor contracts with the SAM interpreter: `<sam-python> -m pytest tests/test_sam_tensor_contracts.py`. The main environment skips that module when PyTorch is absent.

`./run models validate --engine all --audio /path/input.wav --device cuda:5 --output-dir .runtime/validation/models-NEW` invokes registered real inference cases sequentially, with private ports and owned services. Omit `--engine` to select enabled models. AuK uses real Qwen transcription; PE models use live DeepSeek. Each case records finite audio/format checks, borrower reuse and owner cleanup. Existing services and prior diagnostics are preserved. See [maintained validation](../../docs/model-validation.md).

`tests/helpers/auk_diagnostic.py` remains a test-only fixture for isolated generation contracts, never an agent or smoke execution path. The private worker protocol accepts `load` for service startup and `edit` / `separate` for inference; these internal operations are not LLM tools.
