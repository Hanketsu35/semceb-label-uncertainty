#!/usr/bin/env bash
# Night queue on the 4B model: E5 complements, E2b prompt variants, then E1 batch-invariance test.
# Starts and stops its own vLLM servers (only processes started by this script).
set -u
cd /path/to/SemCEB
source .venv/bin/activate
EXP=/path/to/work/experiments; LOG=/path/to/work/logs; S=/path/to/work/scripts
wait_ready() { for i in $(seq 1 200); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $1 2>/dev/null || return 1; sleep 3; done; return 1; }
stop_srv() { kill $1 2>/dev/null; for i in $(seq 1 60); do kill -0 $1 2>/dev/null || break; sleep 1; done; sleep 5; }
run() { echo "=== $(date +%H:%M) $*"; python $S/run_variants.py "$@" > $LOG/$2.log 2>&1; echo "exit $? $(grep -c 'Failed to parse' $LOG/$2.log) parse-fails; $(grep -E '^\[' $LOG/$2.log | tail -1)"; }

echo "=== $(date +%H:%M) start 4B server"
/path/to/work/start_vllm.sh > /path/to/work/vllm_server.log 2>&1 & SRV=$!
wait_ready $SRV || { echo "4B server failed"; exit 1; }
run hosted_vllm/qwen3-vl-4b e5_4b $EXP/e5_negation_variants.json
run hosted_vllm/qwen3-vl-4b e2b_para $EXP/e2b_subset.json $EXP/e2b_prompt_paraphrase.txt
run hosted_vllm/qwen3-vl-4b e2b_evid $EXP/e2b_subset.json $EXP/e2b_prompt_evidence.txt
stop_srv $SRV

echo "=== $(date +%H:%M) start 4B server, batch-invariant mode"
VLLM_BATCH_INVARIANT=1 /path/to/work/start_vllm.sh > /path/to/work/vllm_server_bi.log 2>&1 & SRV=$!
if wait_ready $SRV; then
  run hosted_vllm/qwen3-vl-4b e1_bi_a $EXP/e1_unstable.json
  run hosted_vllm/qwen3-vl-4b e1_bi_b $EXP/e1_unstable.json
  stop_srv $SRV
else
  echo "batch-invariant server failed; see /path/to/work/vllm_server_bi.log"
fi
echo "=== $(date +%H:%M) queue done"
