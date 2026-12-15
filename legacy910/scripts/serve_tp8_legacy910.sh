#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/h3/src/minimax-h3-legacy-ascend910
source "${ROOT}/legacy910/scripts/env_legacy910.sh"

export MASTER_PORT="${H3_SERVER_MASTER_PORT:-29651}"
export H3_MODEL_VARIANT="${H3_MODEL_VARIANT:-fl2va}"
export H3_SERVER_PORT="${H3_SERVER_PORT:-51}"
export H3_SERVER_HOST="${H3_SERVER_HOST:-127.0.0.1}"
export H3_MODEL="${H3_MODEL:-/data/model/MiniMax-H3}"
export H3_SCHEDULER_PORT="${H3_SCHEDULER_PORT:-5651}"
export H3_910_ATTENTION_IMPL="${H3_910_ATTENTION_IMPL:-k1}"
export H3_ASCEND910_K1_LIBRARY="${H3_ASCEND910_K1_LIBRARY:-${ROOT}/legacy910/custom_ops/ascend910_k1/_h3_ascend910_k1_tik.cpython-311-aarch64-linux-gnu.so}"
export H3_ASCEND910_TIK_OPP_ROOT="${H3_ASCEND910_TIK_OPP_ROOT:-/data/h3/opp/h3-fa-tik-r3}"
export H3_ASCEND910_TIK_VENDOR="${H3_ASCEND910_TIK_OPP_ROOT}/vendors/customize"
case "${H3_MODEL_VARIANT}" in
  fl2va)
    modulation_custom_op_default=1
    warmup_profile_default=fl2va_context_ir
    warmup_resolutions_default=768x1344
    warmup_duration_default=10.125
    warmup_context_ir_default=/data/h3/inputs/r44-evolution-fl2va/prompt.txt
    warmup_first_frame_default=/data/h3/inputs/r40-evolution-fl2va/first-frame-768x1344.png
    warmup_last_frame_default=/data/h3/inputs/r44-evolution-fl2va/last-frame-10.6s-exposure70-768x1344.png
    ;;
  ref2va)
    modulation_custom_op_default=0
    warmup_profile_default=synthetic
    warmup_resolutions_default="1344x768 768x1344"
    warmup_duration_default=10.0
    warmup_context_ir_default=
    warmup_first_frame_default=
    warmup_last_frame_default=
    ;;
  *) echo "H3_MODEL_VARIANT must be fl2va or ref2va" >&2; exit 2 ;;
esac
export H3_910_MODULATION_CUSTOM_OP="${H3_910_MODULATION_CUSTOM_OP:-${modulation_custom_op_default}}"
export H3_910_EXACT_GEMM_LAYOUT="${H3_910_EXACT_GEMM_LAYOUT:-0}"
export H3_ASCEND910_MODULATION_LIBRARY="${H3_ASCEND910_MODULATION_LIBRARY:-${ROOT}/legacy910/experiments/ascend910_modulation_tik/_h3_ascend910_modulation_production_tik.cpython-311-aarch64-linux-gnu.so}"
export H3_ASCEND910_MODULATION_OPP_ROOT="${H3_ASCEND910_MODULATION_OPP_ROOT:-/data/h3/opp-experiments/h3-modulation-production-r3}"
export H3_ASCEND910_MODULATION_VENDOR="${H3_ASCEND910_MODULATION_OPP_ROOT}/vendors/customize"
export ASCEND_CUSTOM_OPP_PATH="${H3_ASCEND910_TIK_VENDOR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export PYTHONPATH="${H3_ASCEND910_TIK_VENDOR}/op_impl/ai_core/tbe/customize_impl${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${H3_910_MODULATION_CUSTOM_OP}" == "1" ]]; then
  export ASCEND_CUSTOM_OPP_PATH="${H3_ASCEND910_MODULATION_VENDOR}:${ASCEND_CUSTOM_OPP_PATH}"
  export PYTHONPATH="${H3_ASCEND910_MODULATION_VENDOR}/op_impl/ai_core/tbe/customize_impl:${PYTHONPATH}"
fi
export H3_910_SKIP_PADDING_SUFFIX="${H3_910_SKIP_PADDING_SUFFIX:-1}"
export H3_VAE_TILE8_STRICT="${H3_VAE_TILE8_STRICT:-1}"
export H3_VAE_REQUIRED_CANVAS="${H3_VAE_REQUIRED_CANVAS:-768x1344}"
export H3_VAE_STACK_TILING="${H3_VAE_STACK_TILING:-0}"
export H3_VAE_STACK_TILING_BATCH="${H3_VAE_STACK_TILING_BATCH:-2}"
export H3_VAE_DECODE_STACK_TILING="${H3_VAE_DECODE_STACK_TILING:-0}"
export H3_DIT_OFFLOAD_PREFETCH_SIZE="${H3_DIT_OFFLOAD_PREFETCH_SIZE:-1}"
export H3_DIT_RESIDENT_LAYERS="${H3_DIT_RESIDENT_LAYERS:-0}"
# Pad TE token shapes to a multiple of N so regular shapes hit precompiled CANN kernels
export H3_TE_BUCKET="${H3_TE_BUCKET:-192}"
export H3_RESIDENCY_MODE="${H3_RESIDENCY_MODE:-layerwise}"
export H3_TEXT_ENCODER_CPU_OFFLOAD="${H3_TEXT_ENCODER_CPU_OFFLOAD:-false}"
# Keep the 9.70 GB video VAE off the NPU while denoising. The VAE is only used in
# the final decode stage (~20 s of a ~770 s request) but its weights otherwise sit
# in HBM for the whole request doing nothing. Unlike text_encoder offload this is
# output-safe: decode is the last stage, so no denoise steps amplify whatever tiny
# numeric difference the transfer introduces.
export H3_VAE_CPU_OFFLOAD="${H3_VAE_CPU_OFFLOAD:-false}"
export H3_NUMA_BIND="${H3_NUMA_BIND:-1}"
export H3_NUMA_NODE_MAP="${H3_NUMA_NODE_MAP:-6,4,2,0,6,4,2,0}"
export H3_OFFLOAD_COPY_PROFILE="${H3_OFFLOAD_COPY_PROFILE:-0}"
export H3_DIT_BLOCK_PROFILE="${H3_DIT_BLOCK_PROFILE:-0}"
export H3_910_MODULATION_PROFILE="${H3_910_MODULATION_PROFILE:-0}"
export H3_DIT_PROFILE_PREFIXES="${H3_DIT_PROFILE_PREFIXES:-blocks.0,blocks.24,blocks.49,token_refiner.blocks.0,token_refiner.blocks.1}"
export H3_DIT_PROFILE_STEP="${H3_DIT_PROFILE_STEP:-}"
export H3_ATB_MATMUL_SHUFFLE_K_ENABLE="${H3_ATB_MATMUL_SHUFFLE_K_ENABLE:-1}"
export ATB_MATMUL_SHUFFLE_K_ENABLE="${H3_ATB_MATMUL_SHUFFLE_K_ENABLE}"
export H3_910_VIDEO_EMBED_SLICE_COPY="${H3_910_VIDEO_EMBED_SLICE_COPY:-1}"
export H3_910_AUDIO_EMBED_SLICE_COPY="${H3_910_AUDIO_EMBED_SLICE_COPY:-0}"
export H3_910_VIDEO_PATCH_LOCAL_REPLICATE="${H3_910_VIDEO_PATCH_LOCAL_REPLICATE:-0}"
export H3_910_TIMESTEP_EMBED_CACHE="${H3_910_TIMESTEP_EMBED_CACHE:-1}"
export H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES="${H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES:-256}"
final_adaln_cache_default=1
if [[ "${H3_MINIMAX_ADALN_ONLINE:-0}" == "1" ]]; then
  final_adaln_cache_default=0
fi
export H3_910_FINAL_ADALN_CACHE="${H3_910_FINAL_ADALN_CACHE:-${final_adaln_cache_default}}"
export H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES="${H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES:-64}"
export H3_910_TEXT_PRESENTATION_CACHE="${H3_910_TEXT_PRESENTATION_CACHE:-1}"
export H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES:-8}"
export H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES:-2147483648}"
export H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES:-536870912}"
export H3_910_KEYFRAME_ROWS_CACHE="${H3_910_KEYFRAME_ROWS_CACHE:-0}"
export H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES:-32}"
export H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES:-1073741824}"
export H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES:-134217728}"
export H3_MINIMAX_ADALN_ONLINE="${H3_MINIMAX_ADALN_ONLINE:-0}"
export H3_MINIMAX_ADALN_PLAN_WIDTH="${H3_MINIMAX_ADALN_PLAN_WIDTH:-4}"
export H3_AUDIO_DENOISE_TELEMETRY="${H3_AUDIO_DENOISE_TELEMETRY:-0}"
export H3_AUDIO_DIT_PARITY_TELEMETRY="${H3_AUDIO_DIT_PARITY_TELEMETRY:-0}"
export H3_DENOISE_BOUNDARY_TRACE="${H3_DENOISE_BOUNDARY_TRACE:-0}"
export H3_DENOISE_BOUNDARY_TRACE_STEPS="${H3_DENOISE_BOUNDARY_TRACE_STEPS:-2}"
export H3_DIT_FORWARD_SNAPSHOT_DIR="${H3_DIT_FORWARD_SNAPSHOT_DIR:-}"
export H3_DIT_FORWARD_SNAPSHOT_STEP="${H3_DIT_FORWARD_SNAPSHOT_STEP:-0}"
export H3_910_DENOISE_HBM_GATE="${H3_910_DENOISE_HBM_GATE:-1}"
export H3_910_DENOISE_WORKSPACE_BYTES="${H3_910_DENOISE_WORKSPACE_BYTES:-1685915136}"
export H3_910_DENOISE_SAFETY_BYTES="${H3_910_DENOISE_SAFETY_BYTES:-1073741824}"
export H3_910_DENOISE_MAX_PACKED_ROWS="${H3_910_DENOISE_MAX_PACKED_ROWS:-0}"
export H3_910_FP32_RESIDUAL="${H3_910_FP32_RESIDUAL:-1}"
export H3_SAVE_FINAL_LATENTS_DIR="${H3_SAVE_FINAL_LATENTS_DIR:-}"
export H3_WARMUP_MODE="${H3_WARMUP_MODE:-server}"
export H3_WARMUP_RESOLUTIONS="${H3_WARMUP_RESOLUTIONS:-${warmup_resolutions_default}}"
export H3_WARMUP_STEPS="${H3_WARMUP_STEPS:-2}"
export H3_WARMUP_DURATION_SECONDS="${H3_WARMUP_DURATION_SECONDS:-${warmup_duration_default}}"
export H3_WARMUP_PROFILE="${H3_WARMUP_PROFILE:-${warmup_profile_default}}"
export H3_WARMUP_CONTEXT_IR_PATH="${H3_WARMUP_CONTEXT_IR_PATH:-${warmup_context_ir_default}}"
export H3_WARMUP_FIRST_FRAME_PATH="${H3_WARMUP_FIRST_FRAME_PATH:-${warmup_first_frame_default}}"
export H3_WARMUP_LAST_FRAME_PATH="${H3_WARMUP_LAST_FRAME_PATH:-${warmup_last_frame_default}}"

case "${H3_SERVER_PORT}:${H3_SCHEDULER_PORT}:${MASTER_PORT}" in
  *[!0-9:]*) echo "H3 server ports must be integers" >&2; exit 2 ;;
esac

case "${H3_DIT_OFFLOAD_PREFETCH_SIZE}:${H3_DIT_RESIDENT_LAYERS}" in
  *[!0-9:]*|:*|*:)
    echo "H3 DiT offload tuning values must be non-negative integers" >&2
    exit 2
    ;;
esac
if (( H3_DIT_RESIDENT_LAYERS > 50 )); then
  echo "H3_DIT_RESIDENT_LAYERS must be between 0 and 50" >&2
  exit 2
fi
case "${H3_MINIMAX_ADALN_ONLINE}" in
  0) adaln_args=(--minimax-h3-adaln-online false) ;;
  1) adaln_args=(--minimax-h3-adaln-online true) ;;
  *) echo "H3_MINIMAX_ADALN_ONLINE must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "${H3_MINIMAX_ADALN_ONLINE}" == "1" && "${H3_910_FINAL_ADALN_CACHE}" == "1" ]]; then
  echo "H3_MINIMAX_ADALN_ONLINE=1 requires H3_910_FINAL_ADALN_CACHE=0" >&2
  exit 2
fi
case "${H3_DIT_BLOCK_PROFILE}" in
  0|1) ;;
  *) echo "H3_DIT_BLOCK_PROFILE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_DIT_PROFILE_STEP}" in
  ""|*[!0-9]*)
    if [[ -n "${H3_DIT_PROFILE_STEP}" ]]; then
      echo "H3_DIT_PROFILE_STEP must be a non-negative integer" >&2
      exit 2
    fi
    ;;
  *) ;;
esac
case "${H3_910_MODULATION_PROFILE}" in
  0|1) ;;
  *) echo "H3_910_MODULATION_PROFILE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_MODULATION_CUSTOM_OP}" in
  0|1) ;;
  *) echo "H3_910_MODULATION_CUSTOM_OP must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_EXACT_GEMM_LAYOUT}" in
  0|1) ;;
  *) echo "H3_910_EXACT_GEMM_LAYOUT must be 0 or 1" >&2; exit 2 ;;
esac
if [[ "${H3_910_MODULATION_CUSTOM_OP}" == "1" && "${H3_910_FP32_RESIDUAL}" != "1" ]]; then
  echo "H3_910_MODULATION_CUSTOM_OP=1 requires H3_910_FP32_RESIDUAL=1" >&2
  exit 2
fi
if [[ "${H3_910_MODULATION_PROFILE}" == "1" && "${H3_DIT_BLOCK_PROFILE}" != "1" ]]; then
  echo "H3_910_MODULATION_PROFILE=1 requires H3_DIT_BLOCK_PROFILE=1" >&2
  exit 2
fi
if [[ -n "${H3_DIT_PROFILE_STEP}" && "${H3_DIT_BLOCK_PROFILE}" != "1" ]]; then
  echo "H3_DIT_PROFILE_STEP requires H3_DIT_BLOCK_PROFILE=1" >&2
  exit 2
fi
case "${H3_910_VIDEO_EMBED_SLICE_COPY}" in
  0|1) ;;
  *) echo "H3_910_VIDEO_EMBED_SLICE_COPY must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_AUDIO_EMBED_SLICE_COPY}" in
  0|1) ;;
  *) echo "H3_910_AUDIO_EMBED_SLICE_COPY must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_VIDEO_PATCH_LOCAL_REPLICATE}" in
  0|1) ;;
  *) echo "H3_910_VIDEO_PATCH_LOCAL_REPLICATE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_ATB_MATMUL_SHUFFLE_K_ENABLE}" in
  0|1) ;;
  *) echo "H3_ATB_MATMUL_SHUFFLE_K_ENABLE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_DENOISE_BOUNDARY_TRACE}" in
  0|1) ;;
  *) echo "H3_DENOISE_BOUNDARY_TRACE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_DENOISE_BOUNDARY_TRACE_STEPS}" in
  ''|*[!0-9]*|0)
    echo "H3_DENOISE_BOUNDARY_TRACE_STEPS must be a positive integer" >&2
    exit 2
    ;;
esac
case "${H3_DIT_FORWARD_SNAPSHOT_STEP}" in
  ''|*[!0-9]*)
    echo "H3_DIT_FORWARD_SNAPSHOT_STEP must be a non-negative integer" >&2
    exit 2
    ;;
esac
case "${H3_910_DENOISE_HBM_GATE}" in
  0|1) ;;
  *) echo "H3_910_DENOISE_HBM_GATE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_DENOISE_WORKSPACE_BYTES}:${H3_910_DENOISE_SAFETY_BYTES}:${H3_910_DENOISE_MAX_PACKED_ROWS}" in
  *[!0-9:]*|:*|*:|*::* )
    echo "H3 denoise HBM gate values must be non-negative integers" >&2
    exit 2
    ;;
esac
if (( H3_910_DENOISE_WORKSPACE_BYTES == 0 )); then
  echo "H3_910_DENOISE_WORKSPACE_BYTES must be positive" >&2
  exit 2
fi
if (( H3_910_DENOISE_WORKSPACE_BYTES > 8589934592 || H3_910_DENOISE_SAFETY_BYTES > 8589934592 )); then
  echo "H3 denoise HBM workspace and safety values must not exceed 8589934592" >&2
  exit 2
fi
if (( H3_910_DENOISE_MAX_PACKED_ROWS > 1048576 )); then
  echo "H3_910_DENOISE_MAX_PACKED_ROWS must not exceed 1048576" >&2
  exit 2
fi
case "${H3_910_TIMESTEP_EMBED_CACHE}" in
  0|1) ;;
  *) echo "H3_910_TIMESTEP_EMBED_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES}" in
  ''|*[!0-9]*|0)
    echo "H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES must be a positive integer" >&2
    exit 2
    ;;
esac
if (( H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES > 512 )); then
  echo "H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES must not exceed 512" >&2
  exit 2
fi
case "${H3_910_FINAL_ADALN_CACHE}" in
  0|1) ;;
  *) echo "H3_910_FINAL_ADALN_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES}" in
  ''|*[!0-9]*|0)
    echo "H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES must be a positive integer" >&2
    exit 2
    ;;
esac
if (( H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES > 256 )); then
  echo "H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES must not exceed 256" >&2
  exit 2
fi
case "${H3_910_TEXT_PRESENTATION_CACHE}" in
  0|1) ;;
  *) echo "H3_910_TEXT_PRESENTATION_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES}" in
  ''|*[!0-9]*|0)
    echo "H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES must be a positive integer" >&2
    exit 2
    ;;
esac
if (( H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES > 32 )); then
  echo "H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES must not exceed 32" >&2
  exit 2
fi
case "${H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES}:${H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES}" in
  *[!0-9:]*|:*|*:|0:*|*:0)
    echo "H3_910_TEXT_PRESENTATION_CACHE byte limits must be positive integers" >&2
    exit 2
    ;;
esac
if (( H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES > 17179869184 )); then
  echo "H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES must not exceed 17179869184" >&2
  exit 2
fi
if (( H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES > H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES )); then
  echo "H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES must not exceed H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES" >&2
  exit 2
fi
case "${H3_910_KEYFRAME_ROWS_CACHE}" in
  0|1) ;;
  *) echo "H3_910_KEYFRAME_ROWS_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
case "${H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES}" in
  ''|*[!0-9]*|0)
    echo "H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES must be a positive integer" >&2
    exit 2
    ;;
esac
if (( H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES > 128 )); then
  echo "H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES must not exceed 128" >&2
  exit 2
fi
case "${H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES}:${H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES}" in
  *[!0-9:]*|:*|*:|0:*|*:0)
    echo "H3_910_KEYFRAME_ROWS_CACHE byte limits must be positive integers" >&2
    exit 2
    ;;
esac
if (( H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES > 8589934592 )); then
  echo "H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES must not exceed 8589934592" >&2
  exit 2
fi
if (( H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES > H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES )); then
  echo "H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES must not exceed H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES" >&2
  exit 2
fi
case "${H3_MINIMAX_ADALN_PLAN_WIDTH}" in
  ''|*[!0-9]*|0)
    echo "H3_MINIMAX_ADALN_PLAN_WIDTH must be a positive integer" >&2
    exit 2
    ;;
esac
adaln_args+=(--minimax-h3-adaln-plan-width "${H3_MINIMAX_ADALN_PLAN_WIDTH}")

case "${H3_WARMUP_MODE}" in
  off|request|server) ;;
  *) echo "H3_WARMUP_MODE must be off, request, or server" >&2; exit 2 ;;
esac
case "${H3_WARMUP_PROFILE}" in
  synthetic|fl2va_context_ir) ;;
  *) echo "H3_WARMUP_PROFILE must be synthetic or fl2va_context_ir" >&2; exit 2 ;;
esac
if [[ "${H3_WARMUP_PROFILE}" == "fl2va_context_ir" ]]; then
  if [[ "${H3_MODEL_VARIANT}" != "fl2va" ]]; then
    echo "fl2va_context_ir warmup requires H3_MODEL_VARIANT=fl2va" >&2
    exit 2
  fi
  for warmup_asset in \
    "${H3_WARMUP_CONTEXT_IR_PATH}" \
    "${H3_WARMUP_FIRST_FRAME_PATH}" \
    "${H3_WARMUP_LAST_FRAME_PATH}"; do
    if [[ -z "${warmup_asset}" || ! -r "${warmup_asset}" ]]; then
      echo "fl2va_context_ir warmup requires three readable asset files" >&2
      exit 2
    fi
  done
fi
case "${H3_WARMUP_STEPS}" in
  ''|*[!0-9]*|0) echo "H3_WARMUP_STEPS must be a positive integer" >&2; exit 2 ;;
esac
if ! [[ "${H3_WARMUP_DURATION_SECONDS}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] || \
    ! python - "${H3_WARMUP_DURATION_SECONDS}" <<'PY'
import math
import sys
raise SystemExit(0 if math.isfinite(float(sys.argv[1])) and float(sys.argv[1]) > 0 else 1)
PY
then
  echo "H3_WARMUP_DURATION_SECONDS must be a positive finite number" >&2
  exit 2
fi
if [[ ! "${H3_WARMUP_RESOLUTIONS}" =~ ^[0-9]+x[0-9]+([[:space:]]+[0-9]+x[0-9]+)*$ ]]; then
  echo "H3_WARMUP_RESOLUTIONS must contain WIDTHxHEIGHT values" >&2
  exit 2
fi

test -f "${H3_TP8_CHECKPOINT_ROOT}/manifest.json"
test -f "${H3_ASCEND910_K1_LIBRARY}"
test -f "${H3_ASCEND910_TIK_VENDOR}/op_proto/libcust_op_proto.so"
test -f "${H3_ASCEND910_TIK_VENDOR}/op_impl/ai_core/tbe/config/ascend910_95/aic-ascend910_95-ops-info.json"
if [[ "${H3_910_MODULATION_CUSTOM_OP}" == "1" ]]; then
  test -f "${H3_ASCEND910_MODULATION_LIBRARY}"
  test -f "${H3_ASCEND910_MODULATION_VENDOR}/op_proto/libcust_op_proto.so"
  test -f "${H3_ASCEND910_MODULATION_VENDOR}/op_impl/ai_core/tbe/config/ascend910/aic-ascend910-ops-info.json"
fi
grep -Fq 'H3_910_ATTENTION_IMPL' \
  "${ROOT}/vendor/sglang/python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_exact.py" || {
  echo "legacy910 K1 selector is not synchronized into vendor/sglang" >&2
  exit 2
}
grep -Fq 'packed segment materialization' \
  "${ROOT}/vendor/sglang/python/sglang/multimodal_gen/runtime/layers/attention/backends/ascend_910_k1.py" || {
  echo "legacy910 K1 adapter is not synchronized into vendor/sglang" >&2
  exit 2
}

read -r -a warmup_resolutions <<< "${H3_WARMUP_RESOLUTIONS}"
warmup_args=(--warmup-mode "${H3_WARMUP_MODE}")
if [[ "${H3_WARMUP_MODE}" != "off" ]]; then
  warmup_args+=(
    --warmup-resolutions "${warmup_resolutions[@]}"
    --warmup-steps "${H3_WARMUP_STEPS}"
    --warmup-duration-seconds "${H3_WARMUP_DURATION_SECONDS}"
  )
fi

case "${H3_RESIDENCY_MODE}" in
  layerwise)
    residency_args=(
      --layerwise-offload-components dit
      --text-encoder-cpu-offload "${H3_TEXT_ENCODER_CPU_OFFLOAD}"
      --vae-cpu-offload "${H3_VAE_CPU_OFFLOAD}"
      --dit-offload-prefetch-size "${H3_DIT_OFFLOAD_PREFETCH_SIZE}"
      --dit-layerwise-resident-layers "${H3_DIT_RESIDENT_LAYERS}"
    )
    ;;
  stagewise)
    # Keep only the component used by the current H3 stage on NPU. This trades
    # one whole-component transfer per use for eliminating 50-layer DiT weight
    # streaming on every denoise step.
    residency_args=(
      --component-residency
      text_encoder=component-offload
      transformer=component-offload
      video_vae=component-offload
      audio_vae=component-offload
    )
    ;;
  *)
    echo "H3_RESIDENCY_MODE must be layerwise or stagewise" >&2
    exit 2
    ;;
esac

model_name_args=()
if [[ -n "${H3_SERVED_MODEL_NAME:-}" ]]; then
  model_name_args=(--served-model-name "${H3_SERVED_MODEL_NAME}")
fi

exec sglang serve \
  --model-type diffusion \
  "${model_name_args[@]}" \
  --model-path "${H3_MODEL}" \
  --model-variant "${H3_MODEL_VARIANT}" \
  --num-gpus 8 \
  --tp-size 8 \
  --ulysses-degree 1 \
  --ring-degree 1 \
  --encoder-parallel fold \
  --attention-backend ASCEND_910_EXACT \
  --enable-torch-compile false \
  --regional-compile false \
  "${adaln_args[@]}" \
  "${warmup_args[@]}" \
  "${residency_args[@]}" \
  --host "${H3_SERVER_HOST}" \
  --port "${H3_SERVER_PORT}" \
  --master-port "${MASTER_PORT}" \
  --scheduler-port "${H3_SCHEDULER_PORT}" \
  --dist-timeout 1800 \
  --output-path /data/h3/outputs
