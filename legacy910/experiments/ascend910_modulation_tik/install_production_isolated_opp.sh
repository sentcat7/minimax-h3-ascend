#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_ROOT="${1:-}"
CANN_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
CANN_ARCH="${CANN_ROOT}/aarch64-linux"

if [[ -z "${TARGET_ROOT}" || "${TARGET_ROOT}" != /* || "${TARGET_ROOT}" == "/" ]]; then
  echo "usage: $0 /absolute/isolated/opp-root" >&2
  exit 2
fi
if [[ -e "${TARGET_ROOT}" ]]; then
  echo "target already exists: ${TARGET_ROOT}" >&2
  exit 3
fi

VENDOR="${TARGET_ROOT}/vendors/customize"
IMPL="${VENDOR}/op_impl/ai_core/tbe/customize_impl"
install -d -m 0750 "${IMPL}" "${VENDOR}/op_proto"
install -m 0640 \
  "${ROOT}/tbe/impl/h3_modulate_affine_production.py" \
  "${ROOT}/tbe/impl/h3_gate_residual_production.py" \
  "${IMPL}/"

for soc in ascend910 ascend910b ascend910_95; do
  config_dir="${VENDOR}/op_impl/ai_core/tbe/config/${soc}"
  install -d -m 0750 "${config_dir}"
  install -m 0640 \
    "${ROOT}/opp/production-aic-ops-info.json" \
    "${config_dir}/aic-${soc}-ops-info.json"
done

g++ -fPIC -O2 -Wall -std=c++11 -shared \
  -I"${CANN_ARCH}/include" \
  "${ROOT}/op_proto/h3_modulation_production.cpp" \
  -L"${CANN_ARCH}/lib64" -lgraph -lgraph_base \
  -Wl,-rpath,"${CANN_ARCH}/lib64" \
  -o "${VENDOR}/op_proto/libcust_op_proto.so"
chmod 0640 "${VENDOR}/op_proto/libcust_op_proto.so"

printf 'ASCEND_CUSTOM_OPP_PATH=%s\n' "${VENDOR}"
printf 'PYTHONPATH prepend=%s\n' "${IMPL}"
