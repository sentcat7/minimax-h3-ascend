#!/usr/bin/env bash
set -euo pipefail
# Verified native 1344x768 T2VA up to 15s on this legacy Ascend910 TP8 deployment.
# Use the dense preview checkpoint's four-forward request contract, shifts 12/3.
export H3_DIT_RESIDENT_LAYERS=0
export H3_DIT_OFFLOAD_PREFETCH_SIZE=1
export H3_910_MODULATION_CHUNK_ROWS=8192
export H3_TEXT_ENCODER_CPU_OFFLOAD=true
export H3_910_FOLDED_ENCODER_COMPONENT_OFFLOAD=1
export H3_MINIMAX_ADALN_ONLINE=0
export H3_910_FINAL_ADALN_CACHE=1
exec /data/h3/src/minimax-h3-legacy-ascend910/legacy910/scripts/serve_tp8_fasth3_dense.sh
