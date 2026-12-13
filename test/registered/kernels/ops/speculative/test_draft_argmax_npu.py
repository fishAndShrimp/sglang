"""Draft TP reductions must return the full vocabulary's first maximum."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=20, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not is_npu(), reason="NPU is required")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,columns", [(1, 257), (8, 31040), (16, 8193)])
def test_replay_draft_argmax(rows, columns, dtype):
    from sglang.srt.hardware_backend.npu.draft_argmax import local_maxima, merge_maxima
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        pytest.skip("Draft shard reduction requires arch35")
    torch.manual_seed(563)
    scores = torch.randn(8, rows, columns, device="npu", dtype=dtype)

    def forward():
        gathered = torch.stack([local_maxima(scores[r], r * columns) for r in range(8)])
        return merge_maxima(gathered)

    for _ in range(3):
        forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = forward()
    for pattern in range(6):
        scores.normal_()
        if pattern == 1:
            # A tie on both sides of a shard boundary.
            scores[1, :, -1] = scores[2, :, 0] = 100
        elif pattern == 2:
            scores[-1, :, -2:] = float("inf")
        elif pattern == 3:
            scores.fill_(-float("inf"))
        elif pattern == 4:
            scores[2, :, 1] = scores[5, :, 1] = float("nan")
        elif pattern == 5:
            scores[:, ::2, :] = 0
        graph.replay()
        torch.npu.synchronize()
        full = scores.cpu().transpose(0, 1).reshape(rows, -1).float()
        reference = full.argmax(dim=-1, keepdim=True)
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)


def test_reject_incompatible_vocab_layouts():
    from sglang.srt.hardware_backend.npu.draft_argmax import eligible_shard
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    state = SimpleNamespace(
        do_tensor_parallel_all_gather=True,
        do_tensor_parallel_all_gather_dp_attn=False,
        use_tp_lm_head_all_to_all=False,
        use_attn_tp_group=False,
        final_logit_softcapping=None,
        return_full_logits=False,
        beam_trie_output_head=None,
        vocab_size=2048,
    )
    group = SimpleNamespace(world_size=8, rank_in_group=3)
    head = Mock(spec=VocabParallelEmbedding)
    head.weight = torch.empty((256, 8), dtype=torch.bfloat16)
    head.shard_indices = SimpleNamespace(
        num_added_elements_padded=0, num_org_elements=256, org_vocab_start_index=768
    )
    assert eligible_shard(state, head, group).start == 768
    for obj, key, value in (
        (group, "world_size", 4),
        (state, "final_logit_softcapping", 3.0),
        (state, "return_full_logits", True),
        (state, "vocab_size", 2047),
        (state, "use_attn_tp_group", True),
        (state, "do_tensor_parallel_all_gather_dp_attn", True),
        (head.shard_indices, "num_added_elements_padded", 1),
        (head.shard_indices, "org_vocab_start_index", 512),
        (head.shard_indices, "num_org_elements", 250),
    ):
        saved = getattr(obj, key)
        setattr(obj, key, value)
        assert eligible_shard(state, head, group) is None
        setattr(obj, key, saved)
