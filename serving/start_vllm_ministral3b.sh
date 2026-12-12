#!/usr/bin/env bash
# Ministral 3 3B (Mistral AI, Apache-2.0, FP8, vision) for E2a: a non-Qwen model family on the RTX 5070.
# HF-format weights only (consolidated.safetensors not downloaded).
export HF_HOME=/path/to/work/hf_cache
export CUDA_HOME=/path/to/cuda-13.0
# Limit parallel JIT kernel builds: each cicc/cudafe++ job takes ~1.5-2 GB RAM; 20 parallel jobs exhausted the
# 30 GB of RAM on 2026-12-12 01:47 (OOM killer took down the desktop session).
export MAX_JOBS=${MAX_JOBS:-4}
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-300}
# If RAM runs out anyway, let the kernel kill this server first instead of the desktop / Claude app.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
# torch.compile / Triton also compile in parallel during startup.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
source /path/to/work/vllm35-venv/bin/activate
exec vllm serve mistralai/Ministral-3-3B-Instruct-2512 \
  --served-model-name ministral-3b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":2}' \
  "$@"
