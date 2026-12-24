#!/usr/bin/env bash
set -euo pipefail

export PATH="/root/miniconda3/bin:$PATH"
export CONDA_EXE="/root/miniconda3/bin/conda"
export SPEECH_AGENT_NO_BWRAP=1
export SPEECH_AGENT_QUEUE_ON_DEMAND=1
export HF_HOME="/root/autodl-tmp/cache/hf"
export TORCH_HOME="/root/autodl-tmp/cache/torch"
export XDG_CACHE_HOME="/root/autodl-tmp/cache/xdg"
export QWEN_CAPTIONER_API_KEY="$(cat /root/autodl-tmp/.secrets/qwen_captioner_api_key)"

PY="/root/miniconda3/envs/speech-editing-agent/bin/python"
EVAL_DIR="/root/autodl-tmp/eval-suite"
DATASET_DIR="/root/autodl-tmp/MMAE"
SEL_FILE="$EVAL_DIR/selection_human50.json"
API_KEY_FILE="/root/autodl-tmp/.secrets/qwen_captioner_api_key"
QWEN_URL="https://api.siliconflow.cn/v1"
QWEN_MODEL="Qwen/Qwen3-Omni-30B-A3B-Instruct"

EXP_NAME="exp11_worker_python_post_gate_fix"
REPO_DIR="/root/autodl-tmp/editing-agent-v2"
CFG_PATH="$REPO_DIR/config/ablations/exp11_worker_python_post_gate_fix.json"
OUT_DIR="$EVAL_DIR/results/$EXP_NAME"
SCORE_DIR="$EVAL_DIR/scores/$EXP_NAME"
MASTER_LOG="$EVAL_DIR/exp11_human50_master.log"
RUNNER_LOG="$OUT_DIR/runner.log"
SCORER_LOG="$SCORE_DIR/scorer.log"

mkdir -p "$OUT_DIR" "$SCORE_DIR"
rm -f "$EVAL_DIR/EXP11_HUMAN50_DONE"
echo "[$(date '+%F %T')] ===== START EXPERIMENT: $EXP_NAME (human50) =====" | tee -a "$MASTER_LOG"
echo "[$(date '+%F %T')] Repo HEAD: $(git -C "$REPO_DIR" rev-parse --short HEAD)" | tee -a "$MASTER_LOG"

# 1. Start live watch scorer (Qwen3-Omni)
"$PY" -u "$EVAL_DIR/evaluation/v1/mmae.py" \
  --watch-runs-dir "$OUT_DIR" \
  --metrics-output-dir "$SCORE_DIR" \
  --metadata "$DATASET_DIR/metadata_corrected.csv" \
  --selection-file "$SEL_FILE" \
  --base-urls "$QWEN_URL" \
  --model "$QWEN_MODEL" \
  --api-key-file "$API_KEY_FILE" \
  --concurrency 4 \
  --watch-timeout 21600 \
  > "$SCORER_LOG" 2>&1 &
SCORER_PID=$!
echo "$SCORER_PID" > "$EVAL_DIR/exp11_scorer.pid"
echo "[$(date '+%F %T')] Live scorer started pid=$SCORER_PID" | tee -a "$MASTER_LOG"

# 2. Run 50-sample parallel batch (automatically reuses any completed smoke-test outputs)
"$PY" -u "$EVAL_DIR/run_phase1_parallel.py" \
  --repo-dir "$REPO_DIR" \
  --config "$CFG_PATH" \
  --dataset-dir "$DATASET_DIR" \
  --selection-file "$SEL_FILE" \
  --output-dir "$OUT_DIR" \
  --workers 5 \
  --stop-models-after \
  >> "$RUNNER_LOG" 2>&1
RUNNER_RC=$?
echo "[$(date '+%F %T')] Runner finished rc=$RUNNER_RC" | tee -a "$MASTER_LOG"

# 3. Ensure model services stopped
(cd "$REPO_DIR" && ./run --config "$CFG_PATH" models stop) >> "$MASTER_LOG" 2>&1 || true

# 4. Wait for live scorer or run final resume pass
sleep 10
if kill -0 "$SCORER_PID" 2>/dev/null; then
  wait "$SCORER_PID" || true
fi
if [ ! -f "$SCORE_DIR/metrics.json" ] || ! grep -q '"finished": true' "$SCORE_DIR/metrics.json" 2>/dev/null; then
  echo "[$(date '+%F %T')] Running final mmae.py resume pass" | tee -a "$MASTER_LOG"
  "$PY" -u "$EVAL_DIR/evaluation/v1/mmae.py" \
    --watch-runs-dir "$OUT_DIR" \
    --metrics-output-dir "$SCORE_DIR" \
    --metadata "$DATASET_DIR/metadata_corrected.csv" \
    --selection-file "$SEL_FILE" \
    --base-urls "$QWEN_URL" \
    --model "$QWEN_MODEL" \
    --api-key-file "$API_KEY_FILE" \
    --concurrency 4 \
    --watch-timeout 30 \
    >> "$SCORER_LOG" 2>&1 || true
fi

# 5. Run final trajectory audit & archive to /root/autodl-fs/eval-summaries/
"$PY" -u "$EVAL_DIR/audit_exp_trajectories.py" \
  --results-dir "$OUT_DIR" \
  --scores-dir "$SCORE_DIR" \
  > "$OUT_DIR/trajectory_audit_final.txt" 2>&1 || true

mkdir -p /root/autodl-fs/eval-summaries/exp11_human50
cp -f "$SCORE_DIR/metrics.json" "$SCORE_DIR/per_sample.json" "$SCORE_DIR/results.jsonl" "$OUT_DIR/parallel_summary.json" "$OUT_DIR/trajectory_audit_final.txt" /root/autodl-fs/eval-summaries/exp11_human50/ 2>/dev/null || true
tar -C "$EVAL_DIR" -cf - "results/$EXP_NAME" "scores/$EXP_NAME" | zstd -T4 -1 -o /root/autodl-fs/eval-summaries/exp11_human50_full.tar.zst 2>>"$MASTER_LOG" || true

echo "[$(date '+%F %T')] ===== FINISHED EXPERIMENT: $EXP_NAME =====" | tee -a "$MASTER_LOG"
touch "$EVAL_DIR/EXP11_HUMAN50_DONE"