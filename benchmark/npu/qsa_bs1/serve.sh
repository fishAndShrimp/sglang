#!/usr/bin/env bash
# Single-request QSA benchmark on eight NPUs. Set MODEL_PATH before launch.
set -euo pipefail
: "${MODEL_PATH:?set the model directory}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TORCHDYNAMO_DISABLE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=1000 HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_DETERMINISTIC=strict
export SGLANG_SET_CPU_AFFINITY=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_NPU_QSA_OVERLAP_DRAFT_SCHEDULES="${SGLANG_NPU_QSA_OVERLAP_DRAFT_SCHEDULES:-1}"
export SGLANG_NPU_DRAFT_SINGLE_CHAIN="${SGLANG_NPU_DRAFT_SINGLE_CHAIN:-1}"
export SGLANG_NPU_DRAFT_SHARD_TOP1="${SGLANG_NPU_DRAFT_SHARD_TOP1:-1}"
export SGLANG_NPU_GDN_SPLIT_GATE="${SGLANG_NPU_GDN_SPLIT_GATE:-1}"
# A replicated BF16 input table trades memory for fewer TP collectives.
export SGLANG_ENABLE_EMBED_REPLICATION="${SGLANG_ENABLE_EMBED_REPLICATION:-1}"
export SGLANG_NPU_QSA_DRAFT_METADATA_GRAPH="${SGLANG_NPU_QSA_DRAFT_METADATA_GRAPH:-1}"
export SGLANG_NPU_QSA_VERIFY_METADATA_GRAPH="${SGLANG_NPU_QSA_VERIFY_METADATA_GRAPH:-1}"
export SGLANG_NPU_HC_OVERLAP_INJECT="${SGLANG_NPU_HC_OVERLAP_INJECT:-1}"
export SGLANG_NPU_HC_FP32_UP="${SGLANG_NPU_HC_FP32_UP:-1}"
export SGLANG_NPU_QSA_FUSED_VERIFY_REFRESH="${SGLANG_NPU_QSA_FUSED_VERIFY_REFRESH:-1}"
export SGLANG_NPU_QSA_BATCH_DRAFT="${SGLANG_NPU_QSA_BATCH_DRAFT:-1}"
export SGLANG_NPU_CHAIN_VERIFY_PENALTY="${SGLANG_NPU_CHAIN_VERIFY_PENALTY:-1}"
export SGLANG_VIT_ENABLE_CUDA_GRAPH="${SGLANG_VIT_ENABLE_CUDA_GRAPH:-1}"
export SGLANG_NPU_HC_PREFILL_NORM="${SGLANG_NPU_HC_PREFILL_NORM:-1}"
export SGLANG_NPU_QSA_GBSA_PREFILL="${SGLANG_NPU_QSA_GBSA_PREFILL:-1}"
export SGLANG_MM_TENSOR_HASH_THREADS="${SGLANG_MM_TENSOR_HASH_THREADS:-16}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS="${SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS:-1}"
export STREAMS_PER_DEVICE=32 ASCEND_USE_FIA=1
export SGLANG_NPU_USE_MULTI_STREAM=1 SGLANG_ENABLE_OVERLAP_PLAN_STREAM=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128 SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1
export SGLANG_VLM_CACHE_SIZE_MB=0 SGLANG_MM_PRECOMPUTE_HASH=1

python - <<'PY'
import json
import os
from pathlib import Path
p = Path(os.environ["MODEL_PATH"]) / "config.json"
c = json.loads(p.read_text())["text_config"]
assert c["indexer_n_heads"] == 4, "This example expects four index heads"
assert c["indexer_budget"] // c["indexer_compress_ratio"] == 512
print("QSA_CONFIG_ON", {k: c[k] for k in ("indexer_n_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio")})
PY
# For a top-one chain, target verification includes one bonus position.
width="${VERIFY_WIDTH:-4}"
if [[ ! "$width" =~ ^[2-8]$ ]]; then
    echo "VERIFY_WIDTH must be between 2 and 8" >&2
    exit 2
fi

cmd=(python -m sglang.launch_server
  --model-path "$MODEL_PATH"
  --served-model-name "${SERVED_MODEL_NAME:-qsa}"
  --host 127.0.0.1 --port "${PORT:-30000}"
  --device npu --attention-backend ascend --nnodes 1 --base-gpu-id 0
  --pre-warm-nccl --tp-size 8 --ep-size 8
  --dtype bfloat16 --mamba-ssm-dtype bfloat16 --page-size 128
  --context-length 65536 --chunked-prefill-size 8192 --max-prefill-tokens 32768
  --max-running-requests 32 --mem-fraction-static 0.8
  --cuda-graph-max-bs-decode 16 --cuda-graph-bs-decode 1 2 4 6 8 10 12 14 16
  --cuda-graph-config "${PREFILL_GRAPH_CONFIG:?provide breakable prefill buckets matching the input sizes}"
  --mamba-radix-cache-strategy extra_buffer
  --random-seed "${RANDOM_SEED:-0}"
  --ple-offload-embedding --ple-offload-backend pinned
  --enable-prefill-delayer --prefill-delayer-max-delay-passes 4
  --enable-multimodal --mm-attention-backend ascend_attn --no-mm-enable-dp-encoder
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder
  --speculative-algorithm NEXTN --speculative-eagle-topk 1
  --speculative-num-steps "$((width - 1))" --speculative-num-draft-tokens "$width"
  --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops
  --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}'
  --model-loader-extra-config '{"enable_multithread_load":false}'
  --enable-metrics --enable-cache-report --enable-request-time-stats-logging
  --log-level info)
exec "${cmd[@]}"
