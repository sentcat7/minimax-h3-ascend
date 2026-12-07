#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SOURCE_ROOT="${H3_ACCTRANSFORMER_ROOT:-${ROOT}/third_party/acctransformer}"
TARGET_ROOT="${1:-${H3_ASCEND910_TIK_OPP_ROOT:-}}"
PATCH_FILE="${ROOT}/legacy910/custom_ops/ascend910_k1/patches/acctransformer-h3-d128-longseq.patch"
EXPERIMENT_PATCH="${H3_ASCEND910_TIK_EXPERIMENT_PATCH:-}"
OPS_INFO="${ROOT}/legacy910/custom_ops/ascend910_k1/opp/aic-ops-info.json"
CANN_ROOT="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
CANN_ARCH="${CANN_ROOT}/aarch64-linux"

if [[ -z "${TARGET_ROOT}" || "${TARGET_ROOT}" != /* || "${TARGET_ROOT}" == "/" ]]; then
  echo "usage: $0 /absolute/isolated/opp-root" >&2
  exit 2
fi
test "$(git -C "${SOURCE_ROOT}" rev-parse --is-inside-work-tree)" = "true"
test "$(git -C "${SOURCE_ROOT}" rev-parse HEAD)" = "1ed103dc579219d580ed2168623489ad9b25ce8b"
test -f "${PATCH_FILE}"
if [[ -n "${EXPERIMENT_PATCH}" ]]; then
  test -f "${EXPERIMENT_PATCH}"
fi
test -f "${OPS_INFO}"
test -f "${CANN_ARCH}/include/graph/operator_reg.h"
test -f "${CANN_ARCH}/lib64/libgraph.so"
test -f "${CANN_ARCH}/lib64/libgraph_base.so"

WORK="$(mktemp -d)"
trap 'rm -rf -- "${WORK}"' EXIT
mkdir -p "${WORK}/infer/flash_attention/tik"
cp -a "${SOURCE_ROOT}/infer/flash_attention/tik/tbe" "${WORK}/infer/flash_attention/tik/"
cp -a "${SOURCE_ROOT}/infer/flash_attention/tik/op_proto" "${WORK}/infer/flash_attention/tik/"
patch --directory "${WORK}" --strip 1 --batch --forward < "${PATCH_FILE}"
if [[ -n "${EXPERIMENT_PATCH}" ]]; then
  git -C "${SOURCE_ROOT}" apply \
    --check --unsafe-paths --directory="${WORK}" "${EXPERIMENT_PATCH}"
  git -C "${SOURCE_ROOT}" apply \
    --unsafe-paths --directory="${WORK}" "${EXPERIMENT_PATCH}"
fi

VENDOR="${TARGET_ROOT}/vendors/customize"
IMPL="${VENDOR}/op_impl/ai_core/tbe/customize_impl"
install -d -m 0750 "${IMPL}" "${VENDOR}/op_proto"
for source in constants.py flash_attention_fwd.py flash_attention_tik.py tik_ops_utils.py; do
  install -m 0640 \
    "${WORK}/infer/flash_attention/tik/tbe/impl/${source}" \
    "${IMPL}/${source}"
done

for soc in ascend910 ascend910b ascend910_95; do
  config_dir="${VENDOR}/op_impl/ai_core/tbe/config/${soc}"
  install -d -m 0750 "${config_dir}"
  install -m 0640 "${OPS_INFO}" "${config_dir}/aic-${soc}-ops-info.json"
done

g++ -fPIC -O2 -Wall -std=c++11 -shared \
  -I"${CANN_ARCH}/include" \
  "${WORK}/infer/flash_attention/tik/op_proto/flash_attention_tik.cpp" \
  -L"${CANN_ARCH}/lib64" -lgraph -lgraph_base \
  -Wl,-rpath,"${CANN_ARCH}/lib64" \
  -o "${VENDOR}/op_proto/libcust_op_proto.so"
chmod 0640 "${VENDOR}/op_proto/libcust_op_proto.so"

printf 'ASCEND_CUSTOM_OPP_PATH=%s\n' "${VENDOR}"
printf 'PYTHONPATH prepend=%s\n' "${IMPL}"
if [[ -n "${EXPERIMENT_PATCH}" ]]; then
  printf 'experiment patch=%s\n' "${EXPERIMENT_PATCH}"
fi
