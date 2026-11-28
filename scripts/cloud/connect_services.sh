#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
: "${CLIENT_PYTHON:?Set CLIENT_PYTHON to the existing Agent main interpreter}"
exec "$CLIENT_PYTHON" "$script_dir/connections.py" "$@"
