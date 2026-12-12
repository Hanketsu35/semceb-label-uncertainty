#!/usr/bin/env bash
# Re-run the full-context join mode (fixed result saving) on the 8 multi-column product x product joins, SF100.
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
echo "=== $(date +%H:%M) start 4B server"
/path/to/work/start_vllm.sh > /path/to/work/vllm_server_joins_full.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "server failed"; exit 1; }
PYTHONHASHSEED=0 python $S/gt_join.py hosted_vllm/qwen3-vl-4b join_full 100 full $EXP/join_pp_multi.json > $LOG/join_full2.log 2>&1
echo "exit $? $(grep -E '^\[' $LOG/join_full2.log | tail -1)"
kill $SRV; for i in $(seq 1 60); do kill -0 $SRV 2>/dev/null || break; sleep 1; done
echo "=== $(date +%H:%M) queue done"
