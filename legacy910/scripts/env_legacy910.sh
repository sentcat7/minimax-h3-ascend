#!/usr/bin/env bash
# Shared, fail-closed environment for legacy Ascend 910 (PCI d801) TP8 jobs.
# Source this from inside the CANN container before torchrun.
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-30180}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EVENT_TIMEOUT="${HCCL_EVENT_TIMEOUT:-0}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-256}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

export SGLANG_ASCEND_PROFILE=legacy_910_d801
export H3_REQUIRE_ALL_RANKS_ACTIVE=1
export H3_EXTERNAL_TORCHRUN=1
export H3_REUSE_WORLD_HCCL_GROUP=1
export H3_TP8_CHECKPOINT_ROOT="${H3_TP8_CHECKPOINT_ROOT:-/data/h3/checkpoints/MiniMax-H3-legacy910-tp8-fp16-v3}"
export H3_TP8_LOAD_EVIDENCE_DIR="${H3_TP8_LOAD_EVIDENCE_DIR:-/data/h3/outputs/tp8-load}"

export PYTHONPATH="${PYTHONPATH:-}:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages"
export PYTHONPATH="${PYTHONPATH}:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe"

rank_log="${RANK:-launcher}"
export ASCEND_PROCESS_LOG_PATH="/data/h3/logs/ascend/${rank_log}"
mkdir -p /data/h3/logs/ascend /data/h3/cache/compile
