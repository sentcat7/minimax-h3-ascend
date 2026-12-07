#!/usr/bin/env bash
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh

H3_K1_PROBE_ROOT="${H3_K1_PROBE_ROOT:-/data/h3/src/minimax-h3-legacy-ascend910}"
H3_K1_NATIVE_PROFILE_OUTPUT="${H3_K1_NATIVE_PROFILE_OUTPUT:?set output JSON path}"
H3_ASCEND910_K1_LIBRARY="${H3_ASCEND910_K1_LIBRARY:?set diagnostic K1 library path}"
H3_K1_NATIVE_TOKENS="${H3_K1_NATIVE_TOKENS:-78336}"
H3_K1_NATIVE_WARMUPS="${H3_K1_NATIVE_WARMUPS:-10}"
H3_K1_NATIVE_REPEATS="${H3_K1_NATIVE_REPEATS:-1}"
H3_K1_NATIVE_DEVICE_ID="${H3_K1_NATIVE_DEVICE_ID:-0}"
H3_ASCEND910_TIK_OPP_ROOT="${H3_ASCEND910_TIK_OPP_ROOT:-/data/h3/opp/h3-fa-tik-r3}"
H3_ASCEND910_TIK_VENDOR="${H3_ASCEND910_TIK_OPP_ROOT}/vendors/customize"

export H3_ASCEND910_K1_LIBRARY
export ASCEND_RT_VISIBLE_DEVICES="${H3_K1_NATIVE_DEVICE_ID}"
export ASCEND_CUSTOM_OPP_PATH="${H3_ASCEND910_TIK_VENDOR}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export PYTHONPATH="${H3_ASCEND910_TIK_VENDOR}/op_impl/ai_core/tbe/customize_impl${PYTHONPATH:+:${PYTHONPATH}}"

exec python3 \
  "${H3_K1_PROBE_ROOT}/legacy910/tools/profile_k1_bridge_parts.py" \
  --native-core-only \
  --tokens "${H3_K1_NATIVE_TOKENS}" \
  --device-id 0 \
  --warmups "${H3_K1_NATIVE_WARMUPS}" \
  --repeats "${H3_K1_NATIVE_REPEATS}" \
  --output "${H3_K1_NATIVE_PROFILE_OUTPUT}"
