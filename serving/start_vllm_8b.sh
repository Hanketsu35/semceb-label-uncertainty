#!/usr/bin/env bash
# Qwen3-VL-8B for SemCEB on the RTX 5070 (12 GB), 4-bit AWQ community quant (cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit, 7.6 GB).
# The official FP8 checkpoint does not fit (see start_vllm_8b_fp8_doesnotfit.sh).
# Same image cap / thread settings as the 4B script; KV cache in fp8 to leave room for batching.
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
exec vllm serve cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit \
  --served-model-name qwen3-vl-8b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --max-num-seqs 32 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.92 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":2,"video":0}' \
  --mm-processor-kwargs '{"size":{"longest_edge":2359296,"shortest_edge":65536}}' \
  "$@"
