#!/bin/bash
# Start the H3 TP8 service on this host.
#
# Everything lives under H3_HOME (default /opt/h3):
#   H3_HOME/src/minimax-h3-legacy-ascend910   patched SGLang fork
#   H3_HOME/checkpoints/...                   the TP8 fp16 checkpoint
#   H3_HOME/venv                              python env with torch_npu
#   H3_HOME/opp/...                           the two custom op packages
#
# The bucket settings are the same ones the production host uses: every prompt
# up to 512 tokens shares one compiled text shape (0.57 s vs 16-176 s cold).
set -euo pipefail
H3_HOME=${H3_HOME:-/opt/h3}
export H3_HOME
export H3_TE_BUCKET="${H3_TE_BUCKET:-512}"
export H3_PREWARM_LENS="${H3_PREWARM_LENS:-512}"
# The 910 build ships video-only: audio generation stays off unless forced on.
export H3_910_DISABLE_AUDIO="${H3_910_DISABLE_AUDIO:-1}"
export H3_TP8_CHECKPOINT_ROOT="${H3_TP8_CHECKPOINT_ROOT:-$H3_HOME/checkpoints/MiniMax-H3-tp8-fp16-v3}"
exec bash "$H3_HOME/launch/serve_tp8_warm.sh" "$@"
