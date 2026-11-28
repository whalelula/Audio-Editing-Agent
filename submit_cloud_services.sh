#!/usr/bin/env bash
# Invoke through your Azure Submitter environment with --config /absolute/path/to/cloud-submit.json.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec python "$project_dir/scripts/cloud/submission.py" "$@"
