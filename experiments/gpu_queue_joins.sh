#!/usr/bin/env bash
# SF100 product x product joins with Qwen3-VL-4B: (A) LOTUS as shipped, all 20; (B) full-context, 8 multi-column;
# (C) LOTUS with two other hash seeds on the 8 multi-column queries (which column per side LOTUS shows changes).
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts; M=hosted_vllm/qwen3-vl-4b
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
run() { local seed=$1 tag=$2; shift 2; echo "=== $(date +%H:%M) seed=$seed tag=$tag $*"; PYTHONHASHSEED=$seed python $S/gt_join.py $M $tag 100 "$@" > $LOG/$tag.log 2>&1; echo "exit $? $(grep -E '^\[' $LOG/$tag.log | tail -1 | tr '\n' ' ')"; }
echo "=== $(date +%H:%M) start 4B server"
/path/to/work/start_vllm.sh > /path/to/work/vllm_server_joins.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "server failed"; exit 1; }
run 0 join_s0 lotus $EXP/join_pp.json
run 0 join_full full $EXP/join_pp_multi.json
run 1 join_s1 lotus $EXP/join_pp_multi.json
run 2 join_s2 lotus $EXP/join_pp_multi.json
stop_srv $SRV
echo "=== $(date +%H:%M) queue done"
