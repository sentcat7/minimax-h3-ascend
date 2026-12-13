#!/bin/bash
# Clear a poisoned H3 host before (re)starting the server.
#
# Why this exists: a failed H3 start leaves orphaned rank processes named
# `sgl_diffusion` (plus small `python` helpers) holding ~20 GB HBM each. The
# launcher's own cleanup uses `pkill -f bin/sglang`, which does NOT match them,
# so one failed start poisons every later start: the next server loads the VAE,
# finds no memory, and dies with "NPU out of memory" -> Gloo "Connection closed
# by peer" -> scheduler gives up after 3 retries.
#
# Usage: ./npu-reset.sh            # kill orphans, wait for HBM to drain
#        NPU_RESET=1 ./npu-reset.sh  # also run npu-smi reset on every card
set -u

pkill -9 -f '[s]gl_diffusion' 2>/dev/null || true
pkill -9 -f '[b]in/sglang' 2>/dev/null || true
pkill -9 -f '[s]gl_diffusion' 2>/dev/null || true

# Wait for the driver to reclaim the memory: a rank that was killed a second
# ago still shows its HBM as used, and starting into that is the same failure.
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
drained=0
for i in $(seq 1 30); do
  snapshot=$(npu-smi info 2>/dev/null) || { echo "[reset] cannot read NPU status" >&2; exit 1; }
  busy=$(printf '%s\n' "$snapshot" | awk -f "$SCRIPT_DIR/hbm-busy.awk") || {
    echo "[reset] unrecognized HBM table; refusing to assume memory is free" >&2; exit 1;
  }
  if [ "$busy" = 0 ] && ! pgrep -f '[s]gl_diffusion' >/dev/null 2>&1; then
    drained=1; break
  fi
  sleep 2
done
[ "$drained" = 1 ] || { echo "[reset] HBM did not drain" >&2; exit 1; }

if [ "${NPU_RESET:-0}" = "1" ]; then
  for id in $(npu-smi info -l 2>/dev/null | sed -n 's/^NPU ID *: *//p'); do
    npu-smi set -t reset -i "$id" -c 0 >/dev/null 2>&1 || true
  done
  sleep 10
fi

echo "[reset] orphans cleared"
