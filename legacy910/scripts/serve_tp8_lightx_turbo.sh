#!/usr/bin/env bash
set -euo pipefail
# Requires this checkpoint's four-step request contract. Run one TP8 service at a time.
export H3_TP8_CHECKPOINT_ROOT=/data/h3/checkpoints/LightX-H3-turbo-v1-768p-tp8-fp16
export H3_SERVED_MODEL_NAME=LightX-H3-Turbo-v1-768p-TP8
export H3_MODEL_VARIANT=fl2va
export H3_WARMUP_MODE=off
export H3_MINIMAX_ADALN_ONLINE="${H3_MINIMAX_ADALN_ONLINE:-0}"
export H3_COMPILE_CACHE_DIR="${H3_COMPILE_CACHE_DIR:-/data/h3/cache/compile-cann910}"
exec /data/h3/serve_tp8_cann910.sh
