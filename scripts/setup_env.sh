#!/usr/bin/env bash
set -euo pipefail
v1_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
speech_conda_exe="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$speech_conda_exe" || ! -x "$speech_conda_exe" ]]; then
    echo 'Conda executable not found. Install Conda or set CONDA_EXE.' >&2
    exit 2
fi
speech_conda_base="$("$speech_conda_exe" info --base)"
export CONDA_EXE="$speech_conda_exe"
exec "$speech_conda_base/bin/python" "$v1_dir/scripts/install_runtime.py" "$@"
