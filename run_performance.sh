#!/usr/bin/env bash
set -eo pipefail
if [[ $# != 2 ]]; then echo 'Usage: bash run_performance.sh {smoke|full} NEW_OUTPUT_DIRECTORY' >&2; exit 2; fi
source "$(dirname -- "${BASH_SOURCE[0]}")/target_env.sh"
exec "$QSFA_PYTHON" "$QSFA_ROOT/benchmarks/sampling/sweep.py" "$@"
