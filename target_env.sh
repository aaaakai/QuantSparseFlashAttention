#!/usr/bin/env bash
# Source this script from Bash on the Ascend host.
QSFA_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || return 1
QSFA_CANN_ROOT=${QSFA_CANN_ROOT:-${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}
if [[ ! -r "$QSFA_CANN_ROOT/set_env.sh" ]]; then
    echo 'Set QSFA_CANN_ROOT to a CANN installation containing set_env.sh, include/ and lib64/.' >&2
    return 1
fi
QSFA_CANN_ROOT=$(cd -- "$QSFA_CANN_ROOT" && pwd) || return 1
QSFA_PYTHON=$(command -v "${QSFA_PYTHON:-python3}") || { echo 'Select a Python environment with torch_npu and CATLASS DSL.' >&2; return 1; }
source "$QSFA_CANN_ROOT/set_env.sh" || return 1
# Some relocated CANN installations set their original install prefix here.
_qsfa_install=${ASCEND_HOME_PATH:-$QSFA_CANN_ROOT}
for _qsfa_var in ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_OPP_PATH ASCEND_AICPU_PATH ASCEND_COMPILER_PATH TOOLCHAIN_HOME LD_LIBRARY_PATH PATH; do
    if [[ -v $_qsfa_var ]]; then
        _qsfa_value=${!_qsfa_var}
        export "$_qsfa_var=${_qsfa_value//"$_qsfa_install"/"$QSFA_CANN_ROOT"}"
    fi
done
export QSFA_ROOT QSFA_CANN_ROOT QSFA_PYTHON
export QSFA_BENCH_SRC="$QSFA_ROOT/benchmarks"
export PYTHONPATH="$QSFA_ROOT/operator:$QSFA_ROOT/aclgraph:$QSFA_ROOT/reference:$QSFA_ROOT/tests:$QSFA_BENCH_SRC${QSFA_CATLASS_SITE:+:$QSFA_CATLASS_SITE}:$QSFA_CANN_ROOT/python/site-packages:$QSFA_CANN_ROOT/python/site-packages/acl${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0} TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
unset _qsfa_install _qsfa_var _qsfa_value
