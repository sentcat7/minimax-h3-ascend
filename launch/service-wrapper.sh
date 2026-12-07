#!/bin/bash
# Keep the systemd unit alive exactly as long as the H3 server is alive, and
# turn the two ways this server goes bad into an automatic restart.
#
# Why this exists: serve_tp8_warm.sh starts the server with `setsid nohup ... &`
# and exits once its warm-up requests finish. Under systemd that makes the
# unit's main process exit ~2-3 minutes after boot, so Restart=always kicks in,
# ExecStartPre's npu-reset kills the server, and any in-flight request dies with
# it. The unit's main process therefore has to be this wrapper, whose lifetime
# is the server's lifetime.
#
# Two failure modes are watched, because they look nothing alike:
#
#   1. The process is gone. Caught by pgrep.
#   2. The process is alive and /health still answers 200, but device memory is
#      corrupt so every request fails in ~11 s. The log shows
#      `index_copy_(): index ... is out of bounds`; health checks cannot see it,
#      so it is caught from the log signature instead.
#
# A third case, the endpoint wedged with the process alive, is caught by the
# health strike counter.
set -u

H3_HOME=${H3_HOME:-/opt/h3}
LOG=${H3_SERVER_LOG:-$H3_HOME/logs/h3-server.log}
HEALTH_STRIKES=${HEALTH_STRIKES:-12}      # 12 x 10 s = 2 min of solid failure
CHECK_INTERVAL=${CHECK_INTERVAL:-10}
# Signatures that mean the device memory is no longer trustworthy. Restarting is
# the only known recovery; a false positive costs one restart, a missed one
# costs the host until someone notices.
CORRUPTION_RE='is out of bounds|ERR00100'

kill_tree() {
  pkill -9 -f '[s]gl_diffusion' 2>/dev/null || true
  pkill -9 -f '[b]in/sglang' 2>/dev/null || true
}

echo "[wrapper] starting warm launcher at $(date '+%F %T')"
H3_HOME="$H3_HOME" bash "$H3_HOME/launch/serve_tp8_warm.sh"
echo "[wrapper] warm launcher finished at $(date '+%F %T'); tracking the server"

# The launcher truncates the log at start, so every hit in it belongs to this
# instance. The baseline still matters when the launcher failed early and the
# file was not truncated.
base_corrupt=$(grep -acE "$CORRUPTION_RE" "$LOG" 2>/dev/null)
base_corrupt=${base_corrupt:-0}
echo "[wrapper] corruption-signature baseline: $base_corrupt"

strikes=0
while :; do
  sleep "$CHECK_INTERVAL"

  if ! pgrep -f '[b]in/sglang' >/dev/null 2>&1; then
    echo "[wrapper] no server process left; exiting so systemd restarts"
    exit 1
  fi

  hits=$(grep -acE "$CORRUPTION_RE" "$LOG" 2>/dev/null)
  hits=${hits:-0}
  if [ "$hits" -gt "$base_corrupt" ]; then
    echo "[wrapper] device-memory corruption signature: $hits hit(s), baseline $base_corrupt"
    echo "[wrapper] $(grep -aE "$CORRUPTION_RE" "$LOG" | tail -1 | cut -c1-220)"
    echo "[wrapper] restarting the whole tree; the server cannot recover by itself"
    kill_tree
    exit 1
  fi

  code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:51/health 2>/dev/null)
  if [ "$code" = "200" ]; then
    strikes=0
    continue
  fi

  strikes=$((strikes + 1))
  echo "[wrapper] health=$code ($strikes/$HEALTH_STRIKES)"
  if [ "$strikes" -ge "$HEALTH_STRIKES" ]; then
    echo "[wrapper] health failed $strikes times; killing the tree so it can restart"
    kill_tree
    exit 1
  fi
done
