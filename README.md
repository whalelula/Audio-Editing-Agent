# Audio Editing Agent — Does an Expert Multi-Modal Subagent Improve Performance?

Codebase, configurations, and reproducible benchmark results for our **CSC5051 (Fall 2026)** final project and **ICASSP 2027 Audio Editing Challenge (Track 2: Agent Track)** submissions.

- **Interactive Audio & Trajectory Showcase (50 Held-out Cases):** [https://whalelula.github.io/audio-editing-agent-cases/](https://whalelula.github.io/audio-editing-agent-cases/) ([Case Repo](https://github.com/whalelula/audio-editing-agent-cases))
- **Challenge Homepage:** [ICASSP 2027 Audio Editing Challenge](https://audio-editing-challenge.github.io/) · **Dataset:** [MMAE Benchmark](https://huggingface.co/datasets/BoJack/MMAE)

---

## Research Question & Headline Results

Does replacing a flat single-context ReAct audio editing agent (**Method v1**) with a **Router–Worker isolated subagent architecture paired with a context-aware multimodal listening expert (Method v2)** improve end-to-end audio editing under an identical tool space and workspace?

| Method | Branch / Config | Leaderboard (`EMR / IFR / CR %`) | Held-out Qwen3-Omni (`EMR / IFR / CR %`) | Held-out Gemini4-H (`EMR / IFR / CR %`) | DeepSeek Tokens | Omni / Model Calls | Latency (min) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Baseline (`ref`)** | [Official Repo](https://github.com/Audio-Editing-Challenge/Audio-Editing-Challenge-Baseline) (#27 / 32) | 8.60 / 42.18 / 76.24 | 8.0 / 39.0 / 73.7 | 14.0 / 49.4 / 69.7 | — | 0 / 1.92 | 0.16 |
| **Method v1 (`exp1b`)** | `exp/v1-aligned` · `exp1_v1_aligned.json` (#11 / 32) | 21.33 / **63.58** / 89.15 | **18.0** / 43.5 / 88.9 | **28.0** / **68.9** / 86.8 | 1.02M | 6.40 / 2.00 | 8.94 |
| **Method v2 (`exp11`)** | `exp/v2-ablations` · `exp11_worker_python_post_gate_fix.json` (#9 / 32) | **22.00** / 60.07 / **91.24** | 16.0 / **50.2** / **90.5** | 26.0 / 62.8 / **87.0** | 2.43M | 15.18 / 3.50 | 19.89 |

**Key Takeaway:** Method v1 more than doubles Exact Match Rate (EMR) over the Official Baseline via an expanded multi-modal tool suite, sandboxed on-the-fly DSP (`run_python`), auditory perception, and a non-destructive `AudioSample → AudioClip → Playlist` workspace. Method v2 further advances hidden Leaderboard EMR from **21.33% (#11)** to **22.00% (#9)** and improves *Single*-complexity EMR under both judges (**20.0% → 24.0%** Qwen3-Omni; **28.0% → 32.0%** Gemini4-Hydrogen), while revealing a clear **context-isolation vs. cross-session communication trade-off** on tightly coupled *Multi-audio* and *Multi-hop* tasks at $>2\times$ token and latency overhead.

---

## Repository Organization (Three Reported Systems Only)

This repository keeps only the code, configurations, and evaluation artifacts for the three systems analyzed in the report:

| Branch | Experiment | Architecture | Key Config File |
| :--- | :--- | :--- | :--- |
| **`exp/v2-ablations`** *(default)* | **Method v2 (`exp11`)** | Router–Worker context isolation + context-aware `Qwen3-Omni` post-review & delivery gate | `config/ablations/exp11_worker_python_post_gate_fix.json` |
| **`exp/v1-aligned`** | **Method v1 (`exp1b`)** | Single-loop ReAct agent on DSH with identical tools & non-destructive workspace | `config/ablations/exp1_v1_aligned.json` |
| External Baseline | **Official Baseline (`ref`)** | Single-turn `deepseek-v4-flash` router over 5 fixed tools (`speed/volume/pitch/SAM/AuK`) | [Audio-Editing-Challenge-Baseline](https://github.com/Audio-Editing-Challenge/Audio-Editing-Challenge-Baseline) |

Key directories on this branch:
- `speech_agent/` — Core Python package: non-destructive workspace (`audio/`), Router–Worker orchestration & `delivery_gate` (`execution/`), context-aware multimodal expert (`perception/expert_review.py`), model service adapters (`models/`), and sandboxed Python executor (`execution/project_python.py`).
- `dsh_plugins/` — DeepSeek Harness (DSH) TypeScript plugins (`session-control/delegation.ts`, `session-control/qwen.ts`, and `roles/` domain SOP skills for Router and Worker).
- `config/` — Clean configuration files (`default.json`, `local.example.json`, `profiles/all-audio.json`, and `ablations/exp11_worker_python_post_gate_fix.json`).
- `experiments/benchmark_scores/` — Frozen 50-sample held-out split (`selection_human50.json`, seed 42, 473 corrected rubrics) and per-sample Qwen3-Omni & Gemini4-Hydrogen scores for all three reported experiments.
- `experiments/eval_scripts/` — Batch runner (`run_phase1_parallel.py`, `run_exp11_human50.sh`), MMAE scorer (`evaluation/v1/mmae.py`), and trajectory audit (`audit_exp_trajectories.py`).

---

## One-Command Table Reproduction

All benchmark tables (**Table 1**, **Table 2** complexity breakdown, **Table 3** modality breakdown, bootstrap standard errors, and Qwen3-Omni vs. Gemini4-Hydrogen judge agreement) can be reproduced offline in under 2 seconds from the committed score artifacts:

```bash
python scripts/reproduce_results.py
```

---

## Full End-to-End Reproduction Guide

### 1. Hardware, Software & Pinned Model Versions

- **Hardware used for reported runs:** AutoDL Linux x86_64 (`Ubuntu 22.04`, `CUDA 12.4`), `2 × vGPU-32GB` (5-way task concurrency).
- **LLM Backbone & Prompt Enhancer:** `deepseek-flash` (`reasoning_effort = "high"`, `max_tokens = 32768`, context compaction threshold `0.80`, retain ratio `0.16`) via `https://api.deepseek.com/anthropic` (evaluated Dec 2026).
- **Auditory Perception Expert & Official Judge:** `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`temperature = 0.0`, `max_tokens = 4096`, `window_seconds = 60`) via OpenAI-compatible remote endpoint.
- **Secondary Independent Judge:** `Gemini4-Hydrogen` (low reasoning, 1 run over all 473 corrected rubrics on `selection_human50.json`).
- **Local Neural Audio Engines (identical across Method v1 and Method v2):**
  - `SAM-Audio-Large` (`http://127.0.0.1:18002`, `predict_spans = true`, `reranking_candidates = 8`)
  - `AuK` (`http://127.0.0.1:18003`, `bf16`)
  - `Stable Audio 3` (`http://127.0.0.1:18004`, `medium`, `fp16`, `steps = 8`)
  - `ACE-Step 1.5` (`http://127.0.0.1:18005`, `acestep-v15-base` + `acestep-5Hz-lm-1.7B`, `bf16`, `steps = 50`, `flow_steps = 60`, `cfg = 7.0`)
  - `MOSS-Transcribe-Diarize` (`http://127.0.0.1:18008`)

Exact environment lockfiles are provided in `dependencies/environments/*.lock` and `dependencies/sources.lock.json`.

### 2. Installation

```bash
# Clone Method v2 (default branch: exp/v2-ablations)
git clone https://github.com/whalelula/Audio-Editing-Agent.git editing-agent-v2
cd editing-agent-v2
./scripts/setup_env.sh --base-only

# Optional: clone Method v1 into a sibling directory
git clone --branch exp/v1-aligned --single-branch https://github.com/whalelula/Audio-Editing-Agent.git ../editing-agent-v1
```

Create `config/local.json` from `config/local.example.json` to specify local model weight paths and GPU device assignments, then install model environments and start local services:

```bash
./scripts/setup_env.sh
export DEEPSEEK_API_KEY="your-deepseek-key"
export QWEN_CAPTIONER_API_KEY="your-qwen-endpoint-key"
./run --config config/ablations/exp11_worker_python_post_gate_fix.json models start
```

### 3. Single-Sample Smoke Test (No GPU Required)

```bash
python3 scripts/run_example.py example/task.json
```

This runs the included 2-second waveform example (`example/input.wav`) and writes `runs/half-gain/output.wav` and `runs/half-gain/report.json`.

### 4. Reproducing Held-out 50 Batch Inference & Scoring

Download the [MMAE dataset](https://huggingface.co/datasets/BoJack/MMAE) (`metadata_corrected.csv` and source audio files) to `$DATASET_DIR`, then run:

```bash
# Method v2 (exp11) on frozen selection_human50.json
python3 experiments/eval_scripts/run_phase1_parallel.py \
  --repo-dir . \
  --config config/ablations/exp11_worker_python_post_gate_fix.json \
  --dataset-dir "$DATASET_DIR" \
  --selection-file experiments/benchmark_scores/selection_human50.json \
  --output-dir runs/exp11_human50 \
  --workers 5 \
  --stop-models-after

# Score predictions with frozen Qwen3-Omni judge
python3 experiments/eval_scripts/evaluation/v1/mmae.py \
  --watch-runs-dir runs/exp11_human50 \
  --metrics-output-dir runs/exp11_human50_scores \
  --metadata "$DATASET_DIR/metadata_corrected.csv" \
  --selection-file experiments/benchmark_scores/selection_human50.json \
  --base-urls "https://api.siliconflow.cn/v1" \
  --model "Qwen/Qwen3-Omni-30B-A3B-Instruct" \
  --concurrency 4
```

To reproduce **Method v1 (`exp1b`)**, switch to the `exp/v1-aligned` checkout and pass `--config config/ablations/exp1_v1_aligned.json` with the exact same `selection_human50.json` and scorer command.

---

## Contribution & Acknowledgment

- **Author (CSC5051):** Lu Wang (CUHK-SZ) — experimental design, controlled v1/v2 alignment, `exp11` harness refinements (`worker_python_loop`, `delivery_gate`, `readonly_inspect_worker`, `qwen_only` post-review), full Held-out 50 evaluation across both judges, trajectory/case analysis, visualization site, and final report.
- **External Collaborators:** Chong Jing and Siqi Li — co-development of the shared upstream audio-editing agent infrastructure, model service wrappers, and DSH plugin backbone.
- Developed for **CSC5051: Natural Language Processing (Fall 2026)** at The Chinese University of Hong Kong, Shenzhen (CUHK-SZ).
