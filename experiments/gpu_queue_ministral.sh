#!/usr/bin/env bash
# E2a: a non-Qwen family (Ministral 3 3B): SF1000 ground truth for the 62 filter queries + E5 complements.
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
echo "=== $(date +%H:%M) start Ministral 3B server"
/path/to/work/start_vllm_ministral3b.sh > /path/to/work/vllm_server_ministral.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "Ministral server failed; see /path/to/work/vllm_server_ministral.log"; exit 1; }
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"ministral-3b","messages":[{"role":"user","content":"Claim: a banana is a fruit. Answer only True or False."}],"max_tokens":5,"temperature":0}' | head -c 300; echo
echo "=== $(date +%H:%M) ground truth"
python $S/gt_only.py hosted_vllm/ministral-3b ministral 1000 > $LOG/gt_ministral_sf1000.log 2>&1
echo "exit $? $(grep -c 'Failed to parse' $LOG/gt_ministral_sf1000.log) parse-fails; $(grep -E '^\[' $LOG/gt_ministral_sf1000.log | tail -1)"
echo "=== $(date +%H:%M) E5"
python $S/run_variants.py hosted_vllm/ministral-3b e5_ministral $EXP/e5_negation_variants.json > $LOG/e5_ministral.log 2>&1
echo "exit $? $(grep -c 'Failed to parse' $LOG/e5_ministral.log) parse-fails"
stop_srv $SRV
echo "=== $(date +%H:%M) queue done"
