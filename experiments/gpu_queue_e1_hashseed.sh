#!/usr/bin/env bash
# E1 root cause test: LOTUS parse_cols() returns list(set(cols)), so the column order in the prompt depends on
# PYTHONHASHSEED (random per process). Normal server (no batch invariance, prefix caching on).
# Expect: same seed -> identical labels; seed 0 vs seed 1 (different column order) -> the observed flips.
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
run() { local seed=$1; shift; echo "=== $(date +%H:%M) seed=$seed $*"; PYTHONHASHSEED=$seed python $S/run_variants.py "$@" > $LOG/$2.log 2>&1; echo "exit $? $(grep -E '^\[' $LOG/$2.log | tail -5 | tr '\n' ' ')"; }
echo "=== $(date +%H:%M) start 4B server (normal mode)"
/path/to/work/start_vllm.sh > /path/to/work/vllm_server_hashseed.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "server failed"; exit 1; }
run 0 hosted_vllm/qwen3-vl-4b e1_seed0_a $EXP/e1_unstable.json
run 1 hosted_vllm/qwen3-vl-4b e1_seed1_a $EXP/e1_unstable.json
run 0 hosted_vllm/qwen3-vl-4b e1_seed0_b $EXP/e1_unstable.json
run 1 hosted_vllm/qwen3-vl-4b e1_seed1_b $EXP/e1_unstable.json
stop_srv $SRV
echo "=== $(date +%H:%M) queue done"
