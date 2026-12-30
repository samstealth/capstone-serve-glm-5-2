#!/usr/bin/env bash
# Launch GLM-5.2 on vLLM with tensor parallelism, OpenAI-compatible on :8000.
#
# Every setting is read from the environment (see .env.example); nothing here holds
# a secret. The model and dtype come from MODEL_ID / DTYPE, the GPU split from
# TENSOR_PARALLEL_SIZE / PIPELINE_PARALLEL_SIZE. Which dtype fits which node is
# worked out in engine/quantization_notes.md; the flags are explained one by one in
# engine/engine_args.md.
#
# This needs CUDA GPUs and the vLLM package. It does not run on a laptop. For local
# wiring of the gateway and the harness, use `make mock-engine` instead.

set -euo pipefail

# Default: Z.ai's official pre-quantized FP8 checkpoint on one 8xH200 node, the
# configuration vLLM's GLM-5.2 recipe documents (FACTS §3.1). Serving the BF16 repo
# with on-the-fly FP8 instead downloads ~1.5 TB of weights onto a node you pay for
# by the hour.
MODEL_ID="${MODEL_ID:-zai-org/GLM-5.2-FP8}"
DTYPE="${DTYPE:-auto}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
# MTP draft tokens per step. vLLM's recipe uses 5 for FP8 on 8xH200; 0 turns
# speculative decoding off, which is the baseline to measure the MTP speedup against.
MTP_NUM_SPECULATIVE_TOKENS="${MTP_NUM_SPECULATIVE_TOKENS:-5}"
# The name clients send. MODEL_ID is accepted too, so "zai-org/GLM-5.2" and
# "zai-org/GLM-5.2-FP8" both resolve to this engine.
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-zai-org/GLM-5.2}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-8}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
PORT="${ENGINE_PORT:-8000}"

# A HF token is optional for a public MIT model, but avoids anonymous rate limits
# on a download of several hundred GB. It is read from the environment, never written here.
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
fi

echo "Serving ${MODEL_ID}"
echo "  dtype=${DTYPE}  tensor_parallel=${TENSOR_PARALLEL_SIZE}  pipeline_parallel=${PIPELINE_PARALLEL_SIZE}"
echo "  gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}  max_model_len=${MAX_MODEL_LEN}"
echo "  kv_cache_dtype=${KV_CACHE_DTYPE}  mtp_speculative_tokens=${MTP_NUM_SPECULATIVE_TOKENS}"

# DTYPE picks how the weights are loaded:
#   auto       a pre-quantized checkpoint (zai-org/GLM-5.2-FP8, an AWQ or
#              compressed-tensors repo): vLLM reads the quantization from the
#              checkpoint's own config, so no --quantization flag is passed.
#   fp8        quantize a BF16 checkpoint to FP8 while loading (online).
#   awq|gptq   a 4-bit checkpoint in that classic format.
#   bfloat16   unquantized (does not fit one node for GLM-5.2).
QUANT_ARGS=()
case "${DTYPE}" in
  auto)
    QUANT_ARGS=(--dtype auto)
    ;;
  awq|gptq)
    QUANT_ARGS=(--quantization "${DTYPE}" --dtype auto)
    ;;
  fp8)
    QUANT_ARGS=(--dtype auto --quantization fp8)
    ;;
  *)
    QUANT_ARGS=(--dtype "${DTYPE}")
    ;;
esac

# GLM-5.2 ships an MTP layer, so speculative decoding uses the model's own draft
# path. num_speculative_tokens is a starting point: measure acceptance length and
# ITL with it on and off (0) before keeping it.
SPEC_ARGS=()
if [[ "${MTP_NUM_SPECULATIVE_TOKENS}" != "0" ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_NUM_SPECULATIVE_TOKENS}}")
fi

SERVED_NAMES=("${SERVED_MODEL_NAME}")
if [[ "${MODEL_ID}" != "${SERVED_MODEL_NAME}" ]]; then
  SERVED_NAMES+=("${MODEL_ID}")
fi

exec vllm serve "${MODEL_ID}" \
  "${QUANT_ARGS[@]}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --pipeline-parallel-size "${PIPELINE_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --enable-chunked-prefill \
  ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
  --served-model-name "${SERVED_NAMES[@]}" \
  --host 0.0.0.0 \
  --port "${PORT}"
