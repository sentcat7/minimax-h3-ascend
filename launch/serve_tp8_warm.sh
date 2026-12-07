#!/usr/bin/env bash
# Start H3 TP8, then pre-warm BOTH the text encoder and the DiT packed shapes.
#
# Two separate one-time compile costs exist per process:
#   1) text encoder: ~24 s global init; per-token-shape compiles are removed by
#      H3_TE_BUCKET (pads token ids to a multiple of 64).
#   2) DiT: k1 attention compiles per *text length*, so the first request of a
#      new length costs ~120 s in the denoise stage. Pre-warming common lengths
#      pays that once at boot.
#
# H3_910_EXACT_GEMM_LAYOUT uses transposed-ND weights for the four DiT
# projections: measured 3.1-5.3% lower request time at identical peak HBM.
set -uo pipefail
H3_HOME=${H3_HOME:-/opt/h3}
H3_VENV=${H3_VENV:-$H3_HOME/venv}
H3_MODEL=${H3_MODEL:-$H3_HOME/models/MiniMax-H3}
export H3_WARMUP_MODE=${H3_WARMUP_MODE:-off}
export H3_TE_BUCKET=${H3_TE_BUCKET:-64}
export H3_910_EXACT_GEMM_LAYOUT=${H3_910_EXACT_GEMM_LAYOUT:-1}
export H3_PREWARM_LENS=${H3_PREWARM_LENS:-}
LOG=${H3_SERVER_LOG:-$H3_HOME/logs/h3-server.log}
mkdir -p "$(dirname "$LOG")"

pkill -9 -f "[b]in/sglang" 2>/dev/null || true
sleep 5
: > "$LOG"
setsid nohup bash "$H3_HOME/launch/serve_tp8_cann910.sh" > "$LOG" 2>&1 < /dev/null &

for i in $(seq 1 60); do
  if [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:51/health 2>/dev/null)" = "200" ]; then
    echo "[warm] server healthy after ~$((i * 5))s"
    break
  fi
  sleep 5
done

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
H3_MODEL="$H3_MODEL" H3_PREWARM_LENS="${H3_PREWARM_LENS:-}" "$H3_VENV/bin/python" - <<'PY'
import json, os, time, urllib.request
from transformers import AutoTokenizer

API = "http://127.0.0.1:51"
tk = AutoTokenizer.from_pretrained(os.environ["H3_MODEL"] + "/FL2VA/tokenizer", trust_remote_code=True)
BASE = "a quiet street at dusk with warm light and soft shadows"


def ids(text):
    return tk(text, add_special_tokens=False)["input_ids"]


def prompt_of_len(n):
    words = []
    cur = ids(BASE)
    filler = ["and", "the", "with", "soft", "slow", "warm", "light", "shadow"]
    i = 0
    while len(cur) < n:
        words.append(filler[i % len(filler)])
        i += 1
        cur = ids(BASE + " " + " ".join(words))
    while len(cur) > n and words:
        words.pop()
        cur = ids(BASE + " " + " ".join(words)) if words else ids(BASE)
    if len(cur) > n:
        return None, cur[:n]
    return BASE + (" " + " ".join(words) if words else ""), cur


def submit(prompt, seed, steps):
    p = {"task": "t2va", "prompt": prompt, "conditions": [],
         "target": {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 4.0},
         "seed": seed, "num_inference_steps": steps,
         "flow_shift": 12, "audio_flow_shift": 3, "enable_cache_dit": False}
    r = urllib.request.Request(API + "/v1/videos", data=json.dumps(p).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))["id"]


def wait(vid, timeout=1800):
    t0 = time.time()
    errors = 0
    while True:
        time.sleep(6)
        try:
            with urllib.request.urlopen(API + "/v1/videos/" + vid, timeout=60) as f:
                d = json.load(f)
            errors = 0
        except Exception as exc:
            # Bound the error path: a 404 (server restarted, request lost) would
            # otherwise loop forever and orphan this client.
            errors += 1
            if time.time() - t0 > timeout:
                return "TIMEOUT", time.time() - t0
            if errors >= 20:
                return f"POLL_ERROR({type(exc).__name__})", time.time() - t0
            continue
        if d.get("status") in ("completed", "failed"):
            return d.get("status"), time.time() - t0
        if time.time() - t0 > timeout:
            return "TIMEOUT", time.time() - t0


st, dt = wait(submit(BASE, 1, 2))
print(f"[warm] TE init: {st} {dt:.0f}s")

lens = [int(x) for x in os.environ.get("H3_PREWARM_LENS", "").split(",") if x.strip()]
for n in lens:
    text, cur = prompt_of_len(n)
    if text is None:
        print(f"[warm] len={n}: skipped (cannot build exact prompt)")
        continue
    st, dt = wait(submit(text, 1, 2))
    print(f"[warm] len={n} (actual {len(cur)}): {st} {dt:.0f}s")
PY
echo "[warm] ready"
