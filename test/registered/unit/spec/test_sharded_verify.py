"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_utils, sharded_verify
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    gather_full_logits,
    key_splits,
    keys_to_tokens,
    shard_keys,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

VOCAB = 248320


class _FakeGroup:
    """all_gather_into_tensor over shards held on one device, rank order."""

    def __init__(self, shards):
        self.shards, self.world_size = shards, len(shards)

    def all_gather_into_tensor(self, output, input):
        output.copy_(torch.cat([s.reshape(-1) for s in self.shards]))


class TestShardedPolicy(CustomTestCase):
    def test_native_winners_ignore_padding_and_choose_the_first_tied_token(self):
        neg_inf, nan = float("-inf"), float("nan")
        scores = torch.tensor(
            [
                [1, 5, 5, 0, 5],
                [-9, -8, -7, -6, 4],
                [neg_inf] * 5,
                [-1, -0.0, -2, 0.0, -3],
                [1, nan, 3, nan, 5],
            ],
            dtype=torch.bfloat16,
        )
        padded = torch.nn.functional.pad(scores, (0, 4), value=float("inf"))
        parts = padded.split(3, dim=1)
        expected_pairs = [
            torch.tensor([[5, 1], [-7, 2], [neg_inf, 0], [-0.0, 1], [nan, 1]]),
            torch.tensor([[5, 4], [4, 4], [neg_inf, 3], [0.0, 3], [nan, 3]]),
            torch.tensor([[neg_inf, 5]]).expand(5, 2),
        ]
        for rank, part in enumerate(parts):

            def gather(output, local):
                torch.testing.assert_close(local, expected_pairs[rank], equal_nan=True)
                output.copy_(torch.cat(expected_pairs))

            shard = VocabShard(start=3 * rank, valid=(3, 2, 0)[rank], vocab_size=5)
            group = SimpleNamespace(world_size=3, all_gather_into_tensor=gather)
            tokens = sharded_verify._native_sharded_target_tokens(part, shard, group)
            self.assertTrue(torch.equal(tokens, scores.float().argmax(dim=-1)))

    def test_npu_opt_in_consumes_only_unmodified_greedy_rows(self):
        def eligible(*, facts, logprob=False):
            return eagle_utils._sharded_sampling_applies(
                verify_input=SimpleNamespace(tree_topk=1),
                verify=SimpleNamespace(facts=facts, batch=SimpleNamespace(return_logprob=logprob)),
                has_local_keys=True,
            )

        spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        greedy = SamplingFacts(all_greedy=True)
        with (
            patch.object(eagle_utils, "_is_cuda", False),
            patch.object(eagle_utils, "_npu_greedy_shards", True),
            patch.object(eagle_utils, "get_spec", return_value=spec),
        ):
            self.assertTrue(eligible(facts=greedy))
            self.assertFalse(eligible(facts=greedy, logprob=True))
            self.assertFalse(eligible(facts=SamplingFacts()))
            self.assertFalse(eligible(facts=SamplingFacts(all_greedy=True, logit_bias=True)))
            self.assertFalse(eligible(facts=SamplingFacts(all_greedy=True, custom_logit_processor=True)))
            with patch.object(eagle_utils, "_npu_greedy_shards", False):
                self.assertFalse(eligible(facts=greedy))


def _sharded_tokens(full, tp, split=False):
    width = -(-full.shape[1] // tp)
    splits = key_splits(width) if split else 1
    keys = []
    for rank in range(tp):
        start = rank * width
        part = full[:, start : start + width].contiguous()
        shard = VocabShard(start=start, valid=part.shape[1], vocab_size=full.shape[1])
        keys.append(shard_keys(part, shard, splits).view(-1))
    return keys_to_tokens(torch.cat(keys), tp, splits)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestShardedGreedy(CustomTestCase):
    def test_matches_argmax(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        full = (
            torch.randn(7, VOCAB, device="cuda", generator=generator) * 4
        ).bfloat16()
        peak = full.float().max() + 1
        full[0, 5] = full[0, VOCAB - 3] = peak
        full[1].fill_(1.5)
        full[2].zero_()
        want = torch.argmax(full.float(), dim=-1)
        for split in (False, True):
            self.assertTrue(torch.equal(_sharded_tokens(full, 8, split=split), want))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestGatherFullLogits(CustomTestCase):
    def test_matches_concat_slice_cast(self):
        # the fallback must rebuild the stock gathered logits exactly: rank-major
        # vocabulary columns, cut to the vocabulary, FP32
        full = torch.randn(7, 1000, device="cuda").bfloat16()
        for tp in (2, 8):
            with self.subTest(tp=tp):
                width = -(-1000 // tp)
                padded = torch.nn.functional.pad(full, (0, width * tp - 1000))
                shards = list(padded.split(width, dim=1))
                shard = VocabShard(start=0, valid=width, vocab_size=1000)
                got = gather_full_logits(shards[0], shard, _FakeGroup(shards))
                self.assertTrue(torch.equal(got, full.float()))


_TEMPERATURE_ONLY = dict(facts=SamplingFacts())
_AGENTX_SAMPLING = dict(facts=SamplingFacts(need_top_k=True, need_top_p=True))


if __name__ == "__main__":
    unittest.main()
