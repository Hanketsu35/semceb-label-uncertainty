#!/usr/bin/env bash
# Gemma 3 4B (Google; RedHatAI w4a16 quant, ungated; Gemma Terms of Use apply) for E2a: second non-Qwen family.
export HF_HOME=/path/to/work/hf_cache
export CUDA_HOME=/path/to/cuda-13.0
# Limit parallel JIT kernel builds: each cicc/cudafe++ job takes ~1.5-2 GB RAM; 20 parallel jobs exhausted the
# 30 GB of RAM on 2026-12-12 01:47 (OOM killer took down the desktop session).
export MAX_JOBS=${MAX_JOBS:-2}
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-300}
# If RAM runs out anyway, let the kernel kill this server first instead of the desktop / Claude app.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
# torch.compile / Triton also compile in parallel during startup.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
source /path/to/work/vllm35-venv/bin/activate
exec vllm serve RedHatAI/gemma-3-4b-it-quantized.w4a16 \
  --served-model-name gemma3-4b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":2}' \
  "$@"
