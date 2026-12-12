#!/usr/bin/env bash
# E2b rerun: the first E2b runs never applied the custom prompt (SemCEB sets lm.system_prompt, LOTUS ignores it).
# run_variants.py now passes the prompt to sem_filter directly.
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 600); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
run() { echo "=== $(date +%H:%M) $*"; python $S/run_variants.py "$@" > $LOG/$2.log 2>&1; echo "exit $? $(grep -c 'Failed to parse' $LOG/$2.log) parse-fails; $(grep -c 'custom system prompt is passed' $LOG/$2.log) prompt-patch; $(grep -E '^\[' $LOG/$2.log | tail -1)"; }
echo "=== $(date +%H:%M) start 4B server"
/path/to/work/start_vllm.sh > /path/to/work/vllm_server.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "4B server failed"; exit 1; }
run hosted_vllm/qwen3-vl-4b e2b_para_fix $EXP/e2b_subset.json $EXP/e2b_prompt_paraphrase.txt
run hosted_vllm/qwen3-vl-4b e2b_evid_fix $EXP/e2b_subset.json $EXP/e2b_prompt_evidence.txt
stop_srv $SRV
echo "=== $(date +%H:%M) queue done"
