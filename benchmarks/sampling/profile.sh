#!/usr/bin/env bash
set -eo pipefail
exec "$QSFA_PYTHON" -u "$QSFA_ROOT/benchmarks/main_kernel_benchmark.py" --group smoke \
    --case-file "$QSFA_CASE_FILE" --output "$QSFA_RUN_DIR" --warmup 2 --trials "$QSFA_TRIALS"
