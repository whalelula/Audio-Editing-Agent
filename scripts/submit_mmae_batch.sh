#!/usr/bin/env bash
# Usage: submit_mmae_batch.sh CONFIG PREFLIGHT_REPORT [sbatch options] JOB_SCRIPT
set -euo pipefail
if (( $# < 3 )); then
    echo 'Usage: submit_mmae_batch.sh CONFIG PREFLIGHT_REPORT [sbatch options] JOB_SCRIPT' >&2
    exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
batch_config=$1
preflight_report=$2
shift 2
batch_scheduler=${SBATCH_BIN:-sbatch}
if ! command -v "$batch_scheduler" >/dev/null 2>&1; then
    echo 'sbatch not found. Add Slurm to PATH or set SBATCH_BIN to its absolute path.' >&2
    exit 2
fi
cd "$project_dir"
py="/mnt/data4/zhangjunan/workspace/wanglu/editing-agent-all-modality/.runtime/envs/speech-editing-agent/bin/python"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONHOME PYTHONUSERBASE PYTHONPATH
export PYTHONPATH="$project_dir"
"$py" -s "$project_dir/scripts/preflight_v0.py" --config "$batch_config" --output-file "$preflight_report"
exec "$batch_scheduler" "$@"
