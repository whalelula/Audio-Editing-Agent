#!/usr/bin/env bash
set -euo pipefail
image_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${SKILL_DIR:?Set the absolute server azure-submitter skill directory}"
exec python "$SKILL_DIR/scripts/azure_run.py" --mode gpu -- python "$image_dir/queue_build.py" "$@"
