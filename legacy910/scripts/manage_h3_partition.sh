#!/usr/bin/env bash
set -euo pipefail

# Copyright (c) 2026 lamb031226.
# Owns exactly one MiniMax-H3 TP8 process group inside h3-legacy910.

ROOT="${H3_ROOT:-/data/h3/src/minimax-h3-legacy-ascend910}"
STATE_DIR="${H3_PARTITION_STATE_DIR:-/data/h3/state}"
PID_FILE="${STATE_DIR}/inference.pid"
VARIANT_FILE="${STATE_DIR}/inference.variant"
OWNER_FILE="${STATE_DIR}/inference.owner"
STATE_FILE="${STATE_DIR}/inference-state.json"
LOCK_FILE="${STATE_DIR}/inference.lock"
SERVER_PORT="${H3_SERVER_PORT:-51}"
MASTER_PORT="${H3_SERVER_MASTER_PORT:-29651}"
SCHEDULER_PORT="${H3_SCHEDULER_PORT:-5651}"
FL2VA_CHECKPOINT="${H3_FL2VA_TP8_CHECKPOINT_ROOT:-/data/h3/checkpoints/MiniMax-H3-legacy910-tp8-fp16-v3}"
REF2VA_CHECKPOINT="${H3_REF2VA_TP8_CHECKPOINT_ROOT:-/data/h3/checkpoints/MiniMax-H3-Ref2VA-legacy910-tp8-fp16-v1}"
START_TIMEOUT="${H3_PARTITION_START_TIMEOUT:-1800}"
STOP_TIMEOUT="${H3_PARTITION_STOP_TIMEOUT:-60}"

mkdir -p "${STATE_DIR}" /data/h3/logs
chmod 700 "${STATE_DIR}"

checkpoint_for() {
  case "${1:-}" in
    fl2va) printf '%s\n' "${FL2VA_CHECKPOINT}" ;;
    ref2va) printf '%s\n' "${REF2VA_CHECKPOINT}" ;;
    *) echo "variant must be fl2va or ref2va" >&2; return 2 ;;
  esac
}

pid_cmdline() {
  local pid="${1:?pid required}"
  tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
}

managed_pid_is_valid() {
  local pid="${1:-}" expected_variant expected_owner actual_owner
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  [[ -r "/proc/${pid}/cmdline" && -r "/proc/${pid}/environ" ]] || return 1
  [[ -r "${VARIANT_FILE}" && -r "${OWNER_FILE}" ]] || return 1
  expected_variant="$(tr -d '[:space:]' < "${VARIANT_FILE}")"
  expected_owner="$(tr -d '[:space:]' < "${OWNER_FILE}")"
  [[ "${expected_variant}" == "fl2va" || "${expected_variant}" == "ref2va" ]] || return 1
  [[ "${expected_owner}" =~ ^[0-9a-f]{48}$ ]] || return 1
  actual_owner="$(tr '\0' '\n' < "/proc/${pid}/environ" | sed -n 's/^H3_PARTITION_OWNER_TOKEN=//p' | head -n 1)"
  [[ "${actual_owner}" == "${expected_owner}" ]] || return 1
  python - "${pid}" "${SERVER_PORT}" "${expected_variant}" <<'PY'
import pathlib, sys
pid, port, variant = sys.argv[1:]
argv = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
args = [item.decode(errors="replace") for item in argv if item]
is_serve = any(pathlib.Path(arg).name == "sglang" and i + 1 < len(args) and args[i + 1] == "serve" for i, arg in enumerate(args))
def exact_flag(name, expected):
    return any(arg == name and i + 1 < len(args) and args[i + 1] == expected for i, arg in enumerate(args))
raise SystemExit(0 if is_serve and exact_flag("--port", port) and exact_flag("--model-variant", variant) else 1)
PY
}

managed_pid_exists() {
  local pid="${1:-}"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  [[ -r "/proc/${pid}/cmdline" ]]
}

checkpoint_is_complete() {
  local checkpoint="${1:?checkpoint required}"
  python - "${checkpoint}/manifest.json" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
try:
    manifest = json.loads(path.read_text())
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(0 if isinstance(manifest, dict) and manifest.get("state") == "complete" else 1)
PY
}

read_managed_pid() {
  [[ -r "${PID_FILE}" ]] || return 1
  local pid
  pid="$(tr -d '[:space:]' < "${PID_FILE}")"
  managed_pid_is_valid "${pid}" || return 1
  printf '%s\n' "${pid}"
}

port_is_listening() {
  python - "${SERVER_PORT}" <<'PY'
import socket, sys
sock = socket.socket()
sock.settimeout(0.5)
try:
    listening = sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0
finally:
    sock.close()
raise SystemExit(0 if listening else 1)
PY
}

health_is_ready() {
  curl -fsS --connect-timeout 2 --max-time 4 "http://127.0.0.1:${SERVER_PORT}/health" >/dev/null
}

owner_token_processes_exist() {
  local owner_token="${1:?owner token required}"
  [[ "${owner_token}" =~ ^[0-9a-f]{48}$ ]] || return 2
  python - "${owner_token}" <<'PY'
import pathlib
import sys

token = sys.argv[1].encode()
needle = b"H3_PARTITION_OWNER_TOKEN=" + token

for entry in pathlib.Path("/proc").iterdir():
    if not entry.name.isdigit() or int(entry.name) <= 1:
        continue
    try:
        environment = entry.joinpath("environ").read_bytes().split(b"\0")
        state = entry.joinpath("stat").read_text().split()[2]
    except (OSError, IndexError):
        continue
    if needle in environment and state != "Z":
        raise SystemExit(0)
raise SystemExit(1)
PY
}

signal_owner_token_processes() {
  local owner_token="${1:?owner token required}" signal_name="${2:?signal required}"
  [[ "${owner_token}" =~ ^[0-9a-f]{48}$ ]] || return 2
  case "${signal_name}" in
    TERM|KILL) ;;
    *) return 2 ;;
  esac
  python - "${owner_token}" "${signal_name}" <<'PY'
import os
import pathlib
import signal
import sys

token, signal_name = sys.argv[1:]
needle = b"H3_PARTITION_OWNER_TOKEN=" + token.encode()
signum = {"TERM": signal.SIGTERM, "KILL": signal.SIGKILL}[signal_name]

def still_owned(entry):
    try:
        environment = entry.joinpath("environ").read_bytes().split(b"\0")
        state = entry.joinpath("stat").read_text().split()[2]
    except (OSError, IndexError):
        return False
    return needle in environment and state != "Z"

candidates = []
for entry in pathlib.Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    pid = int(entry.name)
    if pid <= 1 or pid == os.getpid() or not still_owned(entry):
        continue
    candidates.append((pid, entry))

signaled = 0
for pid, entry in sorted(candidates, reverse=True):
    if not still_owned(entry):
        continue
    try:
        os.kill(pid, signum)
    except ProcessLookupError:
        continue
    signaled += 1
print(f"owner-token {signal_name} signaled {signaled} process(es)")
PY
}

write_state() {
  local state="${1:?state}" variant="${2:-}" pid="${3:-0}" message="${4:-}"
  local tmp="${STATE_FILE}.tmp"
  python - "${tmp}" "${state}" "${variant}" "${pid}" "${message}" <<'PY'
import json, pathlib, sys, time
path, state, variant, pid, message = sys.argv[1:]
value = {
    "state": state,
    "variant": variant or None,
    "pid": int(pid or 0),
    "message": message or None,
    "updated_at": time.time(),
}
pathlib.Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
PY
  chmod 600 "${tmp}"
  mv -f "${tmp}" "${STATE_FILE}"
}

stop_locked() {
  local pid pgid deadline owner_token
  if ! pid="$(read_managed_pid)"; then
    if port_is_listening; then
      write_state unmanaged "" 0 "port ${SERVER_PORT} belongs to an unmanaged process"
      echo "refusing to stop unmanaged listener on port ${SERVER_PORT}" >&2
      return 3
    fi
    rm -f "${PID_FILE}" "${VARIANT_FILE}" "${OWNER_FILE}"
    write_state stopped "" 0 "already stopped"
    return 0
  fi

  pgid="$(ps -o pgid= -p "${pid}" | tr -d '[:space:]')"
  if [[ "${pgid}" != "${pid}" ]]; then
    write_state error "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" "${pid}" "managed pid is not its process-group leader"
    echo "refusing unsafe stop: pid ${pid}, pgid ${pgid}" >&2
    return 4
  fi

  owner_token="$(tr -d '[:space:]' < "${OWNER_FILE}")"
  if [[ ! "${owner_token}" =~ ^[0-9a-f]{48}$ ]]; then
    write_state error "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" "${pid}" "managed owner token is invalid"
    return 4
  fi

  write_state stopping "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" "${pid}" "sending TERM to managed process group"
  kill -TERM -- "-${pgid}"
  if ! signal_owner_token_processes "${owner_token}" TERM; then
    write_state error "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" "${pid}" "failed to signal managed owner-token processes"
    return 5
  fi
  deadline=$((SECONDS + STOP_TIMEOUT))
  while owner_token_processes_exist "${owner_token}" && (( SECONDS < deadline )); do
    sleep 1
  done
  if managed_pid_is_valid "${pid}"; then
    kill -KILL -- "-${pgid}"
  fi
  if owner_token_processes_exist "${owner_token}"; then
    if ! signal_owner_token_processes "${owner_token}" KILL; then
      write_state error "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" "${pid}" "failed to kill managed owner-token processes"
      return 5
    fi
    for _ in $(seq 1 20); do
      owner_token_processes_exist "${owner_token}" || break
      sleep 1
    done
  fi
  if owner_token_processes_exist "${owner_token}"; then
    write_state error "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" "${pid}" "managed owner-token descendants did not exit"
    return 5
  fi
  for _ in $(seq 1 20); do
    port_is_listening || break
    sleep 1
  done
  if port_is_listening; then
    write_state error "" 0 "port ${SERVER_PORT} did not release after managed stop"
    return 5
  fi
  rm -f "${PID_FILE}" "${VARIANT_FILE}" "${OWNER_FILE}"
  write_state stopped "" 0 "managed process stopped"
}

start_locked() {
  local variant="${1:?variant required}" checkpoint pid deadline log owner_token
  local modulation_custom_op_default warmup_profile_default warmup_resolutions_default
  local warmup_duration_default warmup_context_ir_default warmup_first_frame_default warmup_last_frame_default
  checkpoint="$(checkpoint_for "${variant}")"
  checkpoint_is_complete "${checkpoint}"
  test -x "${ROOT}/legacy910/scripts/serve_tp8_legacy910.sh"
  case "${variant}" in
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
  esac

  if pid="$(read_managed_pid)"; then
    if [[ "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" == "${variant}" ]] && health_is_ready; then
      write_state ready "${variant}" "${pid}" "already ready"
      return 0
    fi
    echo "a managed partition is already running; use switch" >&2
    return 6
  fi
  if port_is_listening; then
    write_state unmanaged "" 0 "port ${SERVER_PORT} belongs to an unmanaged process"
    echo "refusing to replace unmanaged listener on port ${SERVER_PORT}" >&2
    return 7
  fi

  log="/data/h3/logs/serve-tp8-managed-${variant}.log"
  owner_token="$(python -c 'import secrets; print(secrets.token_hex(24))')"
  write_state starting "${variant}" 0 "launching TP8 partition"
  setsid env \
    H3_PARTITION_OWNER_TOKEN="${owner_token}" \
    H3_MODEL_VARIANT="${variant}" \
    H3_TP8_CHECKPOINT_ROOT="${checkpoint}" \
    H3_SERVER_PORT="${SERVER_PORT}" \
    H3_SERVER_MASTER_PORT="${MASTER_PORT}" \
    H3_SCHEDULER_PORT="${SCHEDULER_PORT}" \
    H3_RESIDENCY_MODE="${H3_RESIDENCY_MODE:-layerwise}" \
    H3_DIT_RESIDENT_LAYERS="${H3_DIT_RESIDENT_LAYERS:-0}" \
    H3_DIT_OFFLOAD_PREFETCH_SIZE="${H3_DIT_OFFLOAD_PREFETCH_SIZE:-1}" \
    H3_VAE_STACK_TILING="${H3_VAE_STACK_TILING:-0}" \
    H3_VAE_STACK_TILING_BATCH="${H3_VAE_STACK_TILING_BATCH:-2}" \
    H3_VAE_DECODE_STACK_TILING="${H3_VAE_DECODE_STACK_TILING:-0}" \
    H3_NUMA_BIND="${H3_NUMA_BIND:-1}" \
    H3_NUMA_NODE_MAP="${H3_NUMA_NODE_MAP:-6,4,2,0,6,4,2,0}" \
    H3_OFFLOAD_COPY_PROFILE="${H3_OFFLOAD_COPY_PROFILE:-0}" \
    H3_DIT_BLOCK_PROFILE="${H3_DIT_BLOCK_PROFILE:-0}" \
    H3_910_MODULATION_PROFILE="${H3_910_MODULATION_PROFILE:-0}" \
    H3_910_MODULATION_CUSTOM_OP="${H3_910_MODULATION_CUSTOM_OP:-${modulation_custom_op_default}}" \
    H3_910_EXACT_GEMM_LAYOUT="${H3_910_EXACT_GEMM_LAYOUT:-0}" \
    H3_ASCEND910_MODULATION_LIBRARY="${H3_ASCEND910_MODULATION_LIBRARY:-${ROOT}/legacy910/experiments/ascend910_modulation_tik/_h3_ascend910_modulation_production_tik.cpython-311-aarch64-linux-gnu.so}" \
    H3_ASCEND910_MODULATION_OPP_ROOT="${H3_ASCEND910_MODULATION_OPP_ROOT:-/data/h3/opp-experiments/h3-modulation-production-r3}" \
    H3_DIT_PROFILE_PREFIXES="${H3_DIT_PROFILE_PREFIXES:-blocks.0,blocks.24,blocks.49,token_refiner.blocks.0,token_refiner.blocks.1}" \
    H3_DIT_PROFILE_STEP="${H3_DIT_PROFILE_STEP:-}" \
    H3_ATB_MATMUL_SHUFFLE_K_ENABLE="${H3_ATB_MATMUL_SHUFFLE_K_ENABLE:-1}" \
    H3_910_VIDEO_EMBED_SLICE_COPY="${H3_910_VIDEO_EMBED_SLICE_COPY:-1}" \
    H3_910_AUDIO_EMBED_SLICE_COPY="${H3_910_AUDIO_EMBED_SLICE_COPY:-0}" \
    H3_910_VIDEO_PATCH_LOCAL_REPLICATE="${H3_910_VIDEO_PATCH_LOCAL_REPLICATE:-0}" \
    H3_910_TIMESTEP_EMBED_CACHE="${H3_910_TIMESTEP_EMBED_CACHE:-1}" \
    H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES="${H3_910_TIMESTEP_EMBED_CACHE_MAX_ENTRIES:-256}" \
    H3_910_FINAL_ADALN_CACHE="${H3_910_FINAL_ADALN_CACHE:-1}" \
    H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES="${H3_910_FINAL_ADALN_CACHE_MAX_ENTRIES:-64}" \
    H3_910_TEXT_PRESENTATION_CACHE="${H3_910_TEXT_PRESENTATION_CACHE:-1}" \
    H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_ENTRIES:-8}" \
    H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_BYTES:-2147483648}" \
    H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES="${H3_910_TEXT_PRESENTATION_CACHE_MAX_SINGLE_ENTRY_BYTES:-536870912}" \
    H3_910_KEYFRAME_ROWS_CACHE="${H3_910_KEYFRAME_ROWS_CACHE:-0}" \
    H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_ENTRIES:-32}" \
    H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_BYTES:-1073741824}" \
    H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES="${H3_910_KEYFRAME_ROWS_CACHE_MAX_SINGLE_ENTRY_BYTES:-134217728}" \
    H3_MINIMAX_ADALN_ONLINE="${H3_MINIMAX_ADALN_ONLINE:-0}" \
    H3_MINIMAX_ADALN_PLAN_WIDTH="${H3_MINIMAX_ADALN_PLAN_WIDTH:-4}" \
    H3_AUDIO_DENOISE_TELEMETRY="${H3_AUDIO_DENOISE_TELEMETRY:-0}" \
    H3_AUDIO_DIT_PARITY_TELEMETRY="${H3_AUDIO_DIT_PARITY_TELEMETRY:-0}" \
    H3_DENOISE_BOUNDARY_TRACE="${H3_DENOISE_BOUNDARY_TRACE:-0}" \
    H3_DENOISE_BOUNDARY_TRACE_STEPS="${H3_DENOISE_BOUNDARY_TRACE_STEPS:-2}" \
    H3_DIT_FORWARD_SNAPSHOT_DIR="${H3_DIT_FORWARD_SNAPSHOT_DIR:-}" \
    H3_DIT_FORWARD_SNAPSHOT_STEP="${H3_DIT_FORWARD_SNAPSHOT_STEP:-0}" \
    H3_910_DENOISE_HBM_GATE="${H3_910_DENOISE_HBM_GATE:-1}" \
    H3_910_DENOISE_WORKSPACE_BYTES="${H3_910_DENOISE_WORKSPACE_BYTES:-1685915136}" \
    H3_910_DENOISE_SAFETY_BYTES="${H3_910_DENOISE_SAFETY_BYTES:-1073741824}" \
    H3_910_DENOISE_MAX_PACKED_ROWS="${H3_910_DENOISE_MAX_PACKED_ROWS:-0}" \
    H3_910_FP32_RESIDUAL="${H3_910_FP32_RESIDUAL:-1}" \
    H3_SAVE_FINAL_LATENTS_DIR="${H3_SAVE_FINAL_LATENTS_DIR:-}" \
    H3_ASCEND910_TIK_OPP_ROOT="${H3_ASCEND910_TIK_OPP_ROOT:-/data/h3/opp/h3-fa-tik-r3}" \
    H3_WARMUP_MODE="${H3_WARMUP_MODE:-server}" \
    H3_WARMUP_RESOLUTIONS="${H3_WARMUP_RESOLUTIONS:-${warmup_resolutions_default}}" \
    H3_WARMUP_STEPS="${H3_WARMUP_STEPS:-2}" \
    H3_WARMUP_DURATION_SECONDS="${H3_WARMUP_DURATION_SECONDS:-${warmup_duration_default}}" \
    H3_WARMUP_PROFILE="${H3_WARMUP_PROFILE:-${warmup_profile_default}}" \
    H3_WARMUP_CONTEXT_IR_PATH="${H3_WARMUP_CONTEXT_IR_PATH:-${warmup_context_ir_default}}" \
    H3_WARMUP_FIRST_FRAME_PATH="${H3_WARMUP_FIRST_FRAME_PATH:-${warmup_first_frame_default}}" \
    H3_WARMUP_LAST_FRAME_PATH="${H3_WARMUP_LAST_FRAME_PATH:-${warmup_last_frame_default}}" \
    bash "${ROOT}/legacy910/scripts/serve_tp8_legacy910.sh" \
    9>&- >> "${log}" 2>&1 < /dev/null &
  pid=$!
  printf '%s\n' "${pid}" > "${PID_FILE}.tmp"
  printf '%s\n' "${variant}" > "${VARIANT_FILE}.tmp"
  printf '%s\n' "${owner_token}" > "${OWNER_FILE}.tmp"
  chmod 600 "${PID_FILE}.tmp" "${VARIANT_FILE}.tmp" "${OWNER_FILE}.tmp"
  mv -f "${PID_FILE}.tmp" "${PID_FILE}"
  mv -f "${VARIANT_FILE}.tmp" "${VARIANT_FILE}"
  mv -f "${OWNER_FILE}.tmp" "${OWNER_FILE}"

  deadline=$((SECONDS + START_TIMEOUT))
  while (( SECONDS < deadline )); do
    if ! managed_pid_exists "${pid}"; then
      rm -f "${PID_FILE}" "${VARIANT_FILE}" "${OWNER_FILE}"
      write_state error "${variant}" "${pid}" "partition process exited during startup"
      return 8
    fi
    if managed_pid_is_valid "${pid}" && health_is_ready; then
      write_state ready "${variant}" "${pid}" "health check passed"
      return 0
    fi
    sleep 2
  done
  write_state error "${variant}" "${pid}" "startup health timeout"
  stop_locked || true
  return 9
}

status_locked() {
  local pid variant
  if pid="$(read_managed_pid)"; then
    variant="$(cat "${VARIANT_FILE}" 2>/dev/null || true)"
    if health_is_ready; then
      write_state ready "${variant}" "${pid}" "health check passed"
    else
      write_state starting "${variant}" "${pid}" "process exists; health not ready"
    fi
  elif port_is_listening; then
    write_state unmanaged "" 0 "port ${SERVER_PORT} belongs to an unmanaged process"
  else
    rm -f "${PID_FILE}" "${VARIANT_FILE}" "${OWNER_FILE}"
    write_state stopped "" 0 "no inference listener"
  fi
  cat "${STATE_FILE}"
}

recover_locked() {
  local pid="${1:?pid required}" variant="${2:?variant required}" pgid owner_token
  checkpoint_for "${variant}" >/dev/null
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 10
  [[ -r "/proc/${pid}/cmdline" && -r "/proc/${pid}/environ" ]] || return 10
  if read_managed_pid >/dev/null 2>&1; then
    echo "refusing recovery while a valid managed partition exists" >&2
    return 11
  fi
  pgid="$(ps -o pgid= -p "${pid}" | tr -d '[:space:]')"
  if [[ "${pgid}" != "${pid}" ]]; then
    echo "refusing recovery: pid ${pid} is not its process-group leader" >&2
    return 12
  fi
  owner_token="$(tr '\0' '\n' < "/proc/${pid}/environ" | sed -n 's/^H3_PARTITION_OWNER_TOKEN=//p' | head -n 1)"
  [[ "${owner_token}" =~ ^[0-9a-f]{48}$ ]] || {
    echo "refusing recovery: process has no valid owner token" >&2
    return 13
  }
  python - "${pid}" "${SERVER_PORT}" "${variant}" <<'PY'
import pathlib, sys
pid, port, variant = sys.argv[1:]
args = [
    item.decode(errors="replace")
    for item in pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if item
]
def exact_flag(name, expected):
    return any(arg == name and i + 1 < len(args) and args[i + 1] == expected for i, arg in enumerate(args))
is_serve = any(pathlib.Path(arg).name == "sglang" and i + 1 < len(args) and args[i + 1] == "serve" for i, arg in enumerate(args))
raise SystemExit(0 if is_serve and exact_flag("--port", port) and exact_flag("--model-variant", variant) else 1)
PY
  port_is_listening && health_is_ready || {
    echo "refusing recovery: listener is not healthy" >&2
    return 14
  }
  printf '%s\n' "${pid}" > "${PID_FILE}.tmp"
  printf '%s\n' "${variant}" > "${VARIANT_FILE}.tmp"
  printf '%s\n' "${owner_token}" > "${OWNER_FILE}.tmp"
  chmod 600 "${PID_FILE}.tmp" "${VARIANT_FILE}.tmp" "${OWNER_FILE}.tmp"
  mv -f "${PID_FILE}.tmp" "${PID_FILE}"
  mv -f "${VARIANT_FILE}.tmp" "${VARIANT_FILE}"
  mv -f "${OWNER_FILE}.tmp" "${OWNER_FILE}"
  managed_pid_is_valid "${pid}" || {
    echo "recovered state failed validation" >&2
    return 15
  }
  write_state ready "${variant}" "${pid}" "recovered existing owner-token partition"
}

command="${1:-status}"
variant="${2:-}"
exec 9>"${LOCK_FILE}"
flock -x 9

case "${command}" in
  start) start_locked "${variant}" ;;
  stop) stop_locked ;;
  switch)
    checkpoint_for "${variant}" >/dev/null
    if current_pid="$(read_managed_pid)" && [[ "$(cat "${VARIANT_FILE}" 2>/dev/null || true)" == "${variant}" ]] && health_is_ready; then
      write_state ready "${variant}" "${current_pid}" "already ready"
    else
      stop_locked
      start_locked "${variant}"
    fi
    ;;
  recover) recover_locked "${2:-}" "${3:-}" ;;
  status) status_locked ;;
  *) echo "usage: $0 {status|start VARIANT|switch VARIANT|stop|recover PID VARIANT}" >&2; exit 2 ;;
esac
