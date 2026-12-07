#!/usr/bin/env bash
set -euo pipefail

RESULT_DIR="${1:?result directory required}"
if [[ "${RESULT_DIR}" != /* || "${RESULT_DIR}" == "/" || -e "${RESULT_DIR}" ]]; then
  echo "result directory must be a fresh non-root absolute path" >&2
  exit 2
fi
install -d -m 0750 "${RESULT_DIR}"

set +e
python "$(dirname "${BASH_SOURCE[0]}")/compile_production_probe.py" \
  --output-dir "${RESULT_DIR}/artifacts" \
  > "${RESULT_DIR}/compile.log" 2>&1
rc=$?
set -e
printf '%s\n' "${rc}" > "${RESULT_DIR}/exit-code.tmp"
mv -f "${RESULT_DIR}/exit-code.tmp" "${RESULT_DIR}/exit-code"
exit "${rc}"
