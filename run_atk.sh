#!/usr/bin/env bash
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
source "$root/env.sh"
export QSFA_MODEL_CAPTURES=$(realpath "${1:?capture directory}")
report_dir=$(realpath -m "${2:?new report directory}")
manifest=$(realpath "${3:-$root/guard/model_96.json}")
mkdir -p "$report_dir"
"$QSFA_PYTHON" "$root/guard/summarize.py" "$manifest" "$QSFA_MODEL_CAPTURES" "$report_dir"
cd "$report_dir"
atk node --backend npu --devices 0 --run_modes sample -o "$report_dir/atk" node --backend cpu --run_modes sample task -c "$manifest" -p "$root/guard/execute_model.py" --task accuracy -to 1800 > "$report_dir/atk-cli.log" 2>&1 || cli_rc=$?
report_python=${GUARD_ATK_ENV:+$GUARD_ATK_ENV/bin/python}
"${report_python:-$QSFA_PYTHON}" "$root/guard/check_reports.py" "$manifest" "$report_dir/l2.json" "$report_dir/atk" "$report_dir" --cli-status "${cli_rc:-0}"
