#!/usr/bin/env bash
# Environment for double-reference validation. GUARD_ATK_ENV may be a separate CLI installation.
source "$(dirname -- "${BASH_SOURCE[0]}")/target_env.sh" || return 1
if [[ -n ${GUARD_ATK_ENV:-} ]]; then export PATH="$GUARD_ATK_ENV/bin:$PATH"; fi
export QSFA_PYTEST_DIR=${QSFA_PYTEST_DIR:-$QSFA_ROOT/guard/pytest_source}
export PYTHONPATH="$QSFA_ROOT/guard:$QSFA_PYTEST_DIR:$PYTHONPATH"
