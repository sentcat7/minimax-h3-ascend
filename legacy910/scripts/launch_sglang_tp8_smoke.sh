#!/usr/bin/env bash
# Verify SGLang TP8 reuses the HCCL WORLD created by external torchrun.
set -euo pipefail

ROOT=/data/h3/src/minimax-h3-legacy-ascend910
source "${ROOT}/legacy910/scripts/env_legacy910.sh"

OUTPUT_DIR="${H3_SGLANG_TP8_SMOKE_DIR:-/data/h3/outputs/sglang-tp8-smoke}"
if [[ -e "${OUTPUT_DIR}" ]]; then
  printf 'Refusing to overwrite existing smoke output: %s\n' "${OUTPUT_DIR}" >&2
  exit 2
fi
export H3_SGLANG_TP8_SMOKE_DIR="${OUTPUT_DIR}"

exec torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=8 \
  --master-addr="${MASTER_ADDR}" \
  --master-port="${MASTER_PORT}" \
  "${ROOT}/legacy910/runtime/sglang_tp8_smoke.py"
