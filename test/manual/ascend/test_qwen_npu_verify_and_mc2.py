"""Check NPU greedy vocab shards and fixed/variable MC2 padding buckets."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    _native_sharded_target_tokens,
)


def test_greedy_shards():
    rows, vocab, width, world = 7, 19, 8, 4
    full = torch.randn(
        rows, vocab, generator=torch.Generator().manual_seed(9)
    ).bfloat16()
    full[0, 1] = full[0, 15] = 9
    full[1] = 0
    full[2] = float("-inf")
    full[3, -1] = 42
    full[4, 7] = full[4, 12] = float("nan")
    expected = full.float().argmax(1).npu()
    full = full.npu()
    padded = torch.nn.functional.pad(full, (0, world * width - vocab), value=100)
    # Replay each rank's local calculation. Capture its actual two-column payload,
    # then supply all four payloads to the real reduction, including an empty rank.
    payloads = []

    class Gather:
        world_size = world

        def all_gather_into_tensor(self, dst, src):
            if len(payloads) < world:
                payloads.append(src.clone())
                dst.zero_()
            else:
                dst.copy_(torch.cat(payloads))

    group = Gather()
    for rank in range(world):
        start = rank * width
        shard = VocabShard(start, min(width, max(0, vocab - start)), vocab)
        _native_sharded_target_tokens(padded[:, start : start + width], shard, group)
    got = _native_sharded_target_tokens(
        padded[:, :width], VocabShard(0, width, vocab), group
    )
    assert torch.equal(got, expected)


@pytest.mark.parametrize("capacity", (64, 128, 256))
def test_mc2_padding(capacity):
    bits = torch.arange(256, device="npu") < 128
    state = SimpleNamespace(_mc2_mask=bits, _pad_buffers={})
    for rows in (1, capacity - 1, 2, 0, capacity):
        x = torch.ones(rows, 8, dtype=torch.bfloat16, device="npu")
        ids = torch.ones(rows, 2, dtype=torch.int32, device="npu")
        weights = torch.ones(rows, 2, device="npu")
        a, b, c, mask = AscendOpsDispatcher._pad_batch(
            state, x, ids, weights, rows, capacity
        )
        assert torch.equal(mask, torch.arange(capacity, device="npu") < rows)
        for result, source in zip((a, b, c), (x, ids, weights)):
            assert torch.equal(result[:rows], source)
            assert not result[rows:].count_nonzero().item()
    assert torch.equal(bits, torch.arange(256, device="npu") < 128)
