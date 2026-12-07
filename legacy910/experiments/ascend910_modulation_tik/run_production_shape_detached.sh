#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${1:?output directory required}"
LIBRARY="${2:?library path required}"
DEVICE="${3:-0}"

if [[ "${OUTPUT_DIR}" != /* || "${OUTPUT_DIR}" == "/" || -e "${OUTPUT_DIR}" ]]; then
  echo "output directory must be a fresh non-root absolute path" >&2
  exit 2
fi
test -f "${LIBRARY}"
install -d -m 0750 "${OUTPUT_DIR}"

set +e
python "$(dirname "${BASH_SOURCE[0]}")/run_production_shape_npu.py" \
  --library "${LIBRARY}" \
  --device "${DEVICE}" \
  > "${OUTPUT_DIR}/run.log" 2>&1
rc=$?
set -e
printf '%s\n' "${rc}" > "${OUTPUT_DIR}/exit-code.tmp"
mv -f "${OUTPUT_DIR}/exit-code.tmp" "${OUTPUT_DIR}/exit-code"
exit "${rc}"
