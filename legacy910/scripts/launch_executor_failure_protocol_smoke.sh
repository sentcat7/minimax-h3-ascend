#!/usr/bin/env bash
# Exercise the real patched ParallelExecutor exception boundary on eight ranks.
set -euo pipefail

ROOT=/data/h3/src/minimax-h3-legacy-ascend910
source "${ROOT}/legacy910/scripts/env_legacy910.sh"

export H3_EXECUTOR_FAILURE_SMOKE_DIR="${H3_EXECUTOR_FAILURE_SMOKE_DIR:-/data/h3/outputs/executor-failure-protocol-smoke}"
export H3_FAILURE_DIR="${H3_FAILURE_DIR:-/data/h3/outputs/executor-failure-protocol-failures}"
if [[ -e "${H3_EXECUTOR_FAILURE_SMOKE_DIR}" || -e "${H3_FAILURE_DIR}" ]]; then
  printf 'Refusing to overwrite executor failure smoke artifacts.\n' >&2
  exit 2
fi

exec torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=8 \
  --master-addr="${MASTER_ADDR}" \
  --master-port="${MASTER_PORT}" \
  "${ROOT}/legacy910/runtime/executor_failure_protocol_smoke.py"
