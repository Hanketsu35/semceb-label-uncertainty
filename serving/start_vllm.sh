#!/usr/bin/env bash
# Start the local vLLM server for SemCEB (Qwen3-VL-4B-Instruct-FP8) on the RTX 5070.
# Memory notes (12 GB card, ~1.1 GB used by the desktop):
#  - cap image size at 2.36 MP (<=2304 vision tokens; dataset images are <=1500x1500 = 2197 tokens).
#    Default processor allows 16.7 MP (16384 tokens) -> vLLM profiles a huge image and leaves no KV cache.
#  - max-num-seqs 64 keeps activation/CUDA-graph memory down.
#  - CUDA 13.0 toolkit (nvcc) lives in /path/to/cuda-13.0 (extracted from the NVIDIA runfile without root;
#    crt/math_functions.h rsqrt/rsqrtf patched with __THROW for glibc 2.42, original kept as .orig).
#    FlashInfer / DeepGEMM JIT-compile their kernels with it.
#  - VLLM_HTTP_TIMEOUT_KEEP_ALIVE raised from 5 s so pooled client connections are not dropped between batches.
export HF_HOME=/path/to/work/hf_cache
export CUDA_HOME=/path/to/cuda-13.0
# Limit parallel JIT kernel builds: each cicc/cudafe++ job takes ~1.5-2 GB RAM; 20 parallel jobs exhausted the
# 30 GB of RAM on 2026-12-12 01:47 (OOM killer took down the desktop session).
export MAX_JOBS=${MAX_JOBS:-4}
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-300}
# Set VLLM_USE_FLASHINFER_SAMPLER=0 before calling this script to fall back to the PyTorch sampler.
# If RAM runs out anyway, let the kernel kill this server first instead of the desktop / Claude app.
echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
# torch.compile / Triton also compile in parallel during startup.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
source /path/to/work/vllm35-venv/bin/activate
exec vllm serve Qwen/Qwen3-VL-4B-Instruct-FP8 \
  --served-model-name qwen3-vl-4b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":2,"video":0}' \
  --mm-processor-kwargs '{"size":{"longest_edge":2359296,"shortest_edge":65536}}' \
  "$@"
