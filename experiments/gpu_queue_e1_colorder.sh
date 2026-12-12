#!/usr/bin/env bash
# E1 follow-up: column-order effect on all 25 multi-column filter queries (sorted vs reversed order).
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
run() { local ord=$1; shift; echo "=== $(date +%H:%M) order=$ord $*"; LOTUS_COL_ORDER=$ord PYTHONHASHSEED=0 python $S/run_variants.py "$@" > $LOG/$2.log 2>&1; echo "exit $? $(grep -E '^\[' $LOG/$2.log | tail -1 | tr '\n' ' ')"; }
echo "=== $(date +%H:%M) start 4B server (normal mode)"
/path/to/work/start_vllm.sh > /path/to/work/vllm_server_colorder.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "server failed"; exit 1; }
run sorted hosted_vllm/qwen3-vl-4b colorder_sorted $EXP/e1_multicol.json
run reversed hosted_vllm/qwen3-vl-4b colorder_reversed $EXP/e1_multicol.json
stop_srv $SRV
echo "=== $(date +%H:%M) queue done"
