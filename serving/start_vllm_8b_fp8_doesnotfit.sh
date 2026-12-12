#!/usr/bin/env bash
# DOES NOT FIT the 12 GB RTX 5070: weights alone take 10.0 GiB (8.9 GiB text-only); every variant (eager, no DeepGEMM,
# text-only, util 0.95-1.0, small batch) ended in OOM or "No available memory for the cache blocks" (11 Dec 2026).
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
export PATH=$CUDA_HOME/bin:$PATH
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-300}
# Set VLLM_USE_FLASHINFER_SAMPLER=0 before calling this script to fall back to the PyTorch sampler.
source /path/to/work/vllm35-venv/bin/activate
exec vllm serve Qwen/Qwen3-VL-8B-Instruct-FP8 \
  --served-model-name qwen3-vl-8b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --max-num-seqs 32 --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":2,"video":0}' \
  --mm-processor-kwargs '{"size":{"longest_edge":2359296,"shortest_edge":65536}}' \
  "$@"
