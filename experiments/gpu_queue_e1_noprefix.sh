#!/usr/bin/env bash
# E1 follow-up: batch-invariant mode did not remove run-to-run flips. Test batch-invariant + no prefix caching.
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
run() { echo "=== $(date +%H:%M) $*"; python $S/run_variants.py "$@" > $LOG/$2.log 2>&1; echo "exit $? $(grep -E '^\[' $LOG/$2.log | tail -1)"; }
echo "=== $(date +%H:%M) start 4B server, batch-invariant, no prefix caching"
VLLM_BATCH_INVARIANT=1 /path/to/work/start_vllm.sh --no-enable-prefix-caching > /path/to/work/vllm_server_bi_nopc.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "server failed"; exit 1; }
run hosted_vllm/qwen3-vl-4b e1_binopc_a $EXP/e1_unstable.json
run hosted_vllm/qwen3-vl-4b e1_binopc_b $EXP/e1_unstable.json
stop_srv $SRV
echo "=== $(date +%H:%M) queue done"
