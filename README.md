# Audio Editing Agent — Method v1 (`exp1b`) & Official Baseline (`ref`)

This branch (`exp/v1-aligned`) contains the aligned **Method v1 (`exp1b`)** codebase—a single-loop ReAct audio editing agent built on DeepSeek Harness (DSH)—along with the evaluation artifacts and reproduction scripts for **Method v1** and the **Official Baseline (`ref`)** reported in our CSC5051 Final Report.

For the main project overview, **Method v2 (`exp11`)**, and cross-method reproduction script, see the default branch [`exp/v2-ablations`](https://github.com/whalelula/Audio-Editing-Agent/tree/exp/v2-ablations) and the interactive case website: [https://whalelula.github.io/audio-editing-agent-cases/](https://whalelula.github.io/audio-editing-agent-cases/).

---

## Overview of Method v1 (`exp1b`)

Method v1 shares the **exact same LLM backbone, neural audio model pool, auditory perception model, sandboxed `run_python` executor, and non-destructive `AudioSample → AudioClip → Playlist` workspace** as Method v2 (`exp11`), isolating the architectural variable to **single-loop ReAct (`subagents.enabled = false`) vs. Router–Worker subagent isolation**:

- **Config:** `config/ablations/exp1_v1_aligned.json`
- **Planner & Prompt Enhancer:** `deepseek-flash` (`reasoning_effort = "high"`, `max_tokens = 32768`)
- **Perception Tools:** On-demand `omni_listen` and `omni_review` backed by `Qwen/Qwen3-Omni-30B-A3B-Instruct` (`temperature = 0.0`), plus `moss_transcribe` (`MOSS-Transcribe-Diarize`)
- **Generative & Separation Tools:** `SAM-Audio-Large`, `AuK`, `Stable Audio 3`, `ACE-Step 1.5`
- **DSP & Timeline Assembly:** Sandboxed `run_python` (NumPy / SciPy / FFmpeg) operating directly on `Project` (`AudioSample`, `AudioClip`, `Playlist`, `render_mix()`)
- **Domain Skills:** `skills/versions/sound_editing_superpowers_v2/` (30+ modular audio-editing SOPs)

---

## Headline Results (Method v1 vs. Official Baseline)

| Method | Leaderboard (`EMR / IFR / CR %`) | Held-out Qwen3-Omni (`EMR / IFR / CR %`) | Held-out Gemini4-H (`EMR / IFR / CR %`) | DeepSeek Tokens | Omni / Model Calls | Latency (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official Baseline (`ref`)** | 8.60 / 42.18 / 76.24 (#27 / 32) | 8.0 / 39.0 / 73.7 | 14.0 / 49.4 / 69.7 | — | 0 / 1.92 | 0.16 |
| **Method v1 (`exp1b`)** | **21.33 / 63.58 / 89.15** (#11 / 32) | **18.0 / 43.5 / 88.9** | **28.0 / 68.9 / 86.8** | 1.02M | 6.40 / 2.00 | 8.94 |

---

## Quick Start & Reproduction

### 1. Setup Environment

```bash
git clone --branch exp/v1-aligned --single-branch https://github.com/whalelula/Audio-Editing-Agent.git editing-agent-v1
cd editing-agent-v1
./scripts/setup_env.sh
```

Configure local weights and GPU assignments in `config/local.json` (copied from `config/local.example.json`) and set `DEEPSEEK_API_KEY` and `QWEN_CAPTIONER_API_KEY`.

### 2. Run Method v1 (`exp1b`) on the Frozen Held-out Split

```bash
./run --config config/ablations/exp1_v1_aligned.json models start

python3 experiments/eval_scripts/run_phase1_parallel.py \
  --repo-dir . \
  --config config/ablations/exp1_v1_aligned.json \
  --dataset-dir "$DATASET_DIR" \
  --selection-file experiments/eval_scripts/selection_human50.json \
  --output-dir runs/exp1b_human50 \
  --workers 5 \
  --stop-models-after
```

### 3. Official Baseline (`ref`) Reference

The Official Baseline results in `experiments/results/ref_official_baseline/` were produced using the official ICASSP 2027 baseline repository ([Audio-Editing-Challenge-Baseline](https://github.com/Audio-Editing-Challenge/Audio-Editing-Challenge-Baseline)) with `deepseek-v4-flash` (`max_tool_calls = 6`, `seed = 44`) over the 5 fixed tools (`speed`, `volume`, `pitch`, `separate`, `generative_edit`) on the same frozen held-out split.
