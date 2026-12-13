"""Exchange only top-one candidates on the TP group during draft decode."""

import torch
import triton
import triton.language as tl


@triton.jit
def _propagate_max(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _first_max(X, Y, offset, N: tl.constexpr, SX: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x = X + row * SX
    # Scan just the values first. Reload the winning tile once to resolve ties
    # at the lowest token ID, including when all logits are negative infinity.
    best = float("-inf")
    tile = 0
    for j in range(0, tl.cdiv(N, BLOCK)):
        column = j * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(x + column, column < N, other=-float("inf")).to(tl.float32)
        current = tl.reduce(values, 0, _propagate_max)
        # Match argmax by preserving the first tile containing a NaN.
        take = (current > best) | ((current != current) & (best == best))
        best = tl.where(take, current, best)
        tile = tl.where(take, j, tile)
    ids = tile * BLOCK + tl.arange(0, BLOCK)
    final = tl.load(x + ids, ids < N, other=-float("inf")).to(tl.float32)
    winner = tl.where(best != best, final != final, final == best)
    idx = tl.min(tl.where(winner, ids, N), 0)
    tl.store(Y + row * 2, best)
    tl.store(Y + row * 2 + 1, (offset + idx).to(tl.float32))


@triton.jit
def _first_rank(X, Y, ROWS: tl.constexpr, RANKS: tl.constexpr):
    # Gathered pairs are contiguous in [rank, row, (value, index)] order.
    row = tl.program_id(0)
    rank = tl.arange(0, RANKS)
    addr = (rank * ROWS + row) * 2
    values = tl.load(X + addr)
    ids = tl.load(X + addr + 1)
    best = tl.reduce(values, 0, _propagate_max)
    match = tl.where(best != best, values != values, values == best)
    idx = tl.min(tl.where(match, ids, float("inf")), 0)
    tl.store(Y + row, idx.to(tl.int64))


def eligible_shard(processor, lm_head, group):
    """Return a shard only for a plain, equally split TP vocabulary."""
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.speculative.sharded_verify import VocabShard

    if (
        # This exchange replaces a single TP all-gather, without DP remapping.
        group.world_size != 8
        or not processor.do_tensor_parallel_all_gather
        or processor.do_tensor_parallel_all_gather_dp_attn
        or processor.use_tp_lm_head_all_to_all
        or processor.use_attn_tp_group
        # These output modes require the full scores or a transformed head.
        or processor.final_logit_softcapping
        or processor.return_full_logits
        or processor.beam_trie_output_head is not None
        or not isinstance(lm_head, VocabParallelEmbedding)
        or hasattr(lm_head, "apply_lora")
        or not hasattr(lm_head, "weight")
        or lm_head.weight.dtype != torch.bfloat16
    ):
        return None
    columns = lm_head.weight.shape[0]
    index = lm_head.shard_indices
    if (
        # A pair stores the global token index as an exact FP32 integer.
        processor.vocab_size >= 2**24
        # Avoid padded or added vocabulary rows and maps with a different stride.
        or columns * group.world_size != processor.vocab_size
        or index.num_added_elements_padded
        or index.num_org_elements != columns
        or index.org_vocab_start_index != columns * group.rank_in_group
    ):
        return None
    return VocabShard(
        start=index.org_vocab_start_index,
        valid=columns,
        vocab_size=processor.vocab_size,
    )


def local_maxima(logits, start):
    rows, n = logits.shape
    assert logits.stride(1) == 1 and rows > 0 and n > 0
    out = logits.new_empty((rows, 2), dtype=torch.float32)
    _first_max[(rows,)](logits, out, start, n, logits.stride(0), 8192, num_warps=1)
    return out


def merge_maxima(parts):
    ranks, rows, _ = parts.shape
    assert ranks == 8 and parts.is_contiguous()
    out = parts.new_empty((rows, 1), dtype=torch.int64)
    _first_rank[(rows,)](parts, out, rows, ranks, num_warps=1)
    return out


def draft_sharded_argmax(logits, shard, group):
    local = local_maxima(logits.contiguous(), shard.start)
    parts = local.new_empty(group.world_size, logits.shape[0], 2)
    group.all_gather_into_tensor(parts.view(-1, 2), local)
    return merge_maxima(parts)
