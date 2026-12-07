#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/h3/src/minimax-h3-legacy-ascend910
source "${ROOT}/legacy910/scripts/env_legacy910.sh"

component="${1:?usage: launch_tp8_manifest_load_smoke.sh text_encoder|transformer}"
case "${component}" in
  text_encoder|transformer) ;;
  *) echo "invalid component: ${component}" >&2; exit 2 ;;
esac

export H3_TP8_LOAD_EVIDENCE_DIR="${H3_TP8_LOAD_EVIDENCE_DIR:-/data/h3/outputs/tp8-load-${component}}"
export H3_TP8_LOAD_SMOKE_DIR="${H3_TP8_LOAD_SMOKE_DIR:-/data/h3/outputs/tp8-load-smoke-${component}}"
log="${H3_TP8_LOAD_LOG:-/data/h3/logs/tp8-manifest-load-${component}.log}"

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=8 \
  --master-addr="${MASTER_ADDR}" \
  --master-port="${MASTER_PORT}" \
  "${ROOT}/legacy910/runtime/tp8_manifest_load_smoke.py" \
  --component "${component}" \
  2>&1 | tee "${log}"
