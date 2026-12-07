#!/usr/bin/env bash
# Launch the external torchrun HCCL bootstrap from inside h3-legacy910.
set -euo pipefail

ROOT=/data/h3/src/minimax-h3-legacy-ascend910
source "${ROOT}/legacy910/scripts/env_legacy910.sh"

echo "Launching a new torchrun process group; this script never kills existing processes." >&2

exec torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=8 \
  --master-addr="${MASTER_ADDR}" \
  --master-port="${MASTER_PORT}" \
  "${ROOT}/legacy910/runtime/torchrun_entry.py"
