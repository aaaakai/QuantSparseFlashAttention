#!/usr/bin/env bash
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
source "$root/env.sh"
output_dir=$(realpath -m "${1:?new working directory}")
manifest=$(realpath "${2:-$root/guard/model_96.json}")
mkdir -p "$output_dir"
"$QSFA_PYTHON" "$root/guard/measure.py" "$manifest" "$output_dir/captures"
bash "$root/run_atk.sh" "$output_dir/captures" "$output_dir/report" "$manifest"
