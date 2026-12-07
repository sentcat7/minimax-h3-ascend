#!/usr/bin/env bash
# CANN 9.1.0 entry point: sets the 910A-specific op roots, then execs the
# patched fork's own TP8 launcher. Everything host-specific is an env var.
set -euo pipefail

H3_HOME=${H3_HOME:-/opt/h3}
ROOT=${H3_SRC:-$H3_HOME/src/minimax-h3-legacy-ascend910}
VENV=${H3_VENV:-$H3_HOME/venv}

set +u
source /usr/local/Ascend/cann-9.1.0/set_env.sh
set -u

export PATH="${VENV}/bin:${PATH}"
export VIRTUAL_ENV="${VENV}"
export PYTHONNOUSERSITE=1

# The two custom op packages (TIK flash-attention and the modulation op) are
# built for 910A + CANN 9.1. Set these if yours live elsewhere.
export H3_ASCEND910_TIK_OPP_ROOT="${H3_ASCEND910_TIK_OPP_ROOT:-$H3_HOME/opp/h3-fa-tik-r3-cann910}"
export H3_ASCEND910_MODULATION_OPP_ROOT="${H3_ASCEND910_MODULATION_OPP_ROOT:-$H3_HOME/opp/h3-modulation-production-r3-cann910}"

export ACL_OP_COMPILER_CACHE_MODE="${ACL_OP_COMPILER_CACHE_MODE:-enable}"
export ACL_OP_COMPILER_CACHE_DIR="${H3_COMPILE_CACHE_DIR:-$H3_HOME/cache/compile-cann910}"
mkdir -p "${ACL_OP_COMPILER_CACHE_DIR}" "$H3_HOME/logs/ascend" "$H3_HOME/outputs"

exec "${ROOT}/legacy910/scripts/serve_tp8_legacy910.sh" "$@"
