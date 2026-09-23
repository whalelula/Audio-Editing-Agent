# Local model engines

`EngineManager(config)` starts one persistent JSONL subprocess per model on first use. Each subprocess uses the existing model repository and Conda Python. Requests are serialized per process. An inference timeout kills that process; a later explicit request starts a fresh process. There is no hidden inference retry.

```python
with EngineManager(config) as engines:
    separated = engines.separate(source_path, description, output_dir, seed=0)
    edited = engines.edit(source_path, instruction, output_dir, seed=0,
                          transcript=qwen_transcript)
```

The manager returns paths to new FLOAT WAV files and metadata. It never writes the source, manages clips, or applies mixing gain. Output names are unique. Separation returns `target_path`, `residual_path`, `scores`, and `metadata`; editing returns `edited_path` and `metadata`.

Required configuration:

- `auk`: `python`, `repo`, `config`, `checkpoint`, `qwen_path`; required `device`; optional, `dtype` (bf16), `nfe` (32), `cfg_strength` (2.0), `timeout` (1800 seconds).
- `sam`: `python`, `repo`, `checkpoint`, `t5_path`, `judge_checkpoint`, `clap_checkpoint`; required `device`, `judge_device`; `span_checkpoint` is required when `predict_spans` is true (default). `reranking_candidates` defaults to 8 and must be an integer >= 1, excluding booleans. Optional `hf_cache` selects the Hugging Face hub cache containing the complete `roberta-base` dependency used by upstream CLAP; otherwise the environment's default cache applies. `timeout` defaults to 1800 seconds. Source/interpreter paths come from the installation record, not user repository overrides.
- `deepseek`: `api_key_env` (DEEPSEEK_API_KEY), `base_url` (https://api.deepseek.com), `model` (deepseek-chat), `timeout` (120 seconds). Credentials are read from the environment, not sent in tool arguments.
- Optional `worker_log_dir`; otherwise each worker gets a unique log in the system temporary directory.

AuK PE receives the supplied Qwen transcript through its ASR provider interface. No Tencent service or local ASR fallback is used. VAD boundary selection is disabled, and generation always receives the full original sample. PE's requested generation duration is retained. Pure speed, gain, and pitch requests are rejected after PE classification and must be routed to planning. PE separation requests are rejected and must use SAM.

The upstream AuK loader keeps weights in float32 despite a bf16 inference argument. This adapter converts its encoder and DiT to the configured dtype after loading, while retaining the original VAE precision. This avoids the observed 24 GB GPU out-of-memory condition without changing upstream code.

SAM uses short lowercase sound descriptions (`speech` for all speech, or `man speaking` for a specifically requested speaker), not editing commands or effect descriptions. By default it predicts spans once on the full input and generates eight candidates sequentially in FP32 with recorded seeds. Spans condition the model; they do not crop the input. Components are staged between CPU and configured GPUs, and target/residual are decoded separately to limit GPU memory. Disabling `predict_spans` removes the span checkpoint requirement, but every candidate is still scored using CLAP and Judge.

Candidate ranking follows the official weighting `5 * CLAP + JudgeOverall`; the lowest candidate index wins a tie. Target and residual are always taken from that same candidate. `scores` refers only to its target. All candidate audio, spans, seeds, scores and the selected index are retained; one multi-candidate separation request counts as one engine call. Missing dependencies or inference/scoring failures are errors, not silent downgrades.

The official judge is loaded directly from `eval/metrics/judge.py` to avoid unrelated evaluation-package imports. Judge scores are unbounded model outputs, not probabilities or an automatic acceptance threshold. Outputs are 48 kHz mono; known model tail padding is trimmed to the input frame count. Reconstruction RMSE is reported, not corrected. `doctor` verifies complete span weights/config/tokenizer/processor, the CLAP weight file and offline RoBERTa config/tokenizer/weights using the selected SAM interpreter; it does not download dependencies.

## Validation

Run lightweight process/contract tests with `python -m pytest tests/test_engines.py` from `v1`. Run the real tensor contracts with the SAM interpreter: `<sam-python> -m pytest tests/test_sam_tensor_contracts.py`. The main environment skips that module when PyTorch is absent.

`python scripts/smoke_engines.py --audio /path/input.wav --engine all --output-dir .runtime/engine-smoke-NEW` executes real local SAM+judge and AuK inference on the first four seconds of the explicitly supplied fixture. The AuK diagnostic runs the test helper `tests/helpers/auk_diagnostic.py`, which reuses AuK generation without PE. The production worker accepts only `edit`; neither EngineManager nor dsh exposes the diagnostic. Use an empty output directory to preserve previous fixtures and reports. It does **not** validate API connectivity, PE decisions, or perceptual editing success.

2026-09-21 validation:

- Nine contract tests passed, including process reuse, timeout/restart, explicit failures, immutable source and separate output files, task boundary enforcement, and isolated judge loading.
- Real SAM plus judge passed: 192000 frames at 48 kHz for both outputs, all finite; reconstruction RMSE 0.01538. JudgeOverall 4.96245; no threshold interpretation.
- Real AuK base passed: 96000 frames at 24 kHz, finite, peak 0.34067, 32 inference steps. Source bytes unchanged.
- Reports: `.runtime/engine-smoke/report-sam.json` and `report-auk.json`. An earlier failed `report-all.json` is retained as debugging evidence (upstream evaluation import issue and fp32 GPU memory exhaustion, both addressed).
- This initial offline run did not exercise paid API or PE; the live follow-up below does.

Live follow-up validation on 2026-09-21 also passed after credentials were supplied:

- `--live-pe` enables actual Qwen transcription and DeepSeek PE. Configure credentials through the environment or the current private configuration file; tokens are never included in reports.
- Qwen transcribed the four-second fixture; PE classified `emotion_edit`, rendered “Make this speech sound happy.”, and applied its native happy-duration factor 1.06.
- AuK generated 101760 finite samples at 24 kHz (4.24 seconds), peak 0.39802; source bytes unchanged. Total transcription, model load, PE, and inference time: 39.0 seconds.
- DeepSeek request model was `deepseek-chat`; the service reported `deepseek-flash` in its response, retained in PE metadata.
- Report: `.runtime/engine-live-pe/report-auk-live-pe.json`. This validates live integration, not subjective emotion quality; final Qwen review is a separate pipeline stage.
