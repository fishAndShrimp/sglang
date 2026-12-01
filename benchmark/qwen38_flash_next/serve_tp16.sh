#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3.8-Flash-Next checkpoint directory}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select sixteen available A3 dies}"

# Single-node communication and allocator settings.
unset ASCEND_LAUNCH_BLOCKING ASCEND_CUSTOM_OPP_PATH
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=1000 HCCL_OP_EXPANSION_MODE=AIV
export SGLANG_SET_CPU_AFFINITY=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32 ASCEND_USE_FIA=1
export SGLANG_NPU_USE_MULTI_STREAM=0 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128 SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1

export SGLANG_NPU_QWEN_MOE_STAGED=1 SGLANG_NPU_QWEN4_GREEDY_SHARDS=1
export SGLANG_VLM_CACHE_SIZE_MB=0 SGLANG_MM_PRECOMPUTE_HASH=1

exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --host 127.0.0.1 --port "${PORT:-30000}" \
  --device npu --attention-backend ascend --nnodes 1 --base-gpu-id 0 --pre-warm-nccl --tp-size 16 --ep-size 16 \
  --attn-dp-size 2 --load-balance-method round_robin \
  --dtype bfloat16 --mamba-ssm-dtype bfloat16 --page-size 128 \
  --context-length 65536 --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-32768}" --max-prefill-tokens 52000 \
  --max-running-requests 96 --max-total-tokens 851968 --mem-fraction-static 0.86 \
  --ple-offload-embedding --ple-offload-backend pinned \
  --cuda-graph-bs-decode 1 2 4 8 16 24 32 40 48 \
  --enable-metrics --enable-prefill-delayer --prefill-delayer-max-delay-passes 4 --disable-radix-cache --trust-remote-code --random-seed 674391960 \
  --enable-multimodal --mm-attention-backend ascend_attn --mm-enable-dp-encoder \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}' \
  --model-loader-extra-config '{"enable_multithread_load":false}'
