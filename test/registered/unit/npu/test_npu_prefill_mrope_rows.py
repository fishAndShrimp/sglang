"""NPU prefill MRoPE rows shared across Qwen3.5 / Qwen4Exp attention layers."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=1, suite="extra-a-test-npu")


def _layer(cache, *, refreshes: bool, rotary=None, dtype=torch.bfloat16):
    rotary = rotary or SimpleNamespace(
        cos_sin_cache=cache,
        mrope_section=[1, 1, 1],
        mrope_interleaved=True,
        rotary_dim=cache.shape[-1],
    )
    norm = SimpleNamespace(gemma_weight=torch.ones(4), variance_epsilon=1e-6)
    return SimpleNamespace(
        rotary_emb=rotary,
        refreshes_rope_cos_sin=refreshes,
        qkv_proj=lambda hidden: (torch.zeros(hidden.shape[0], 8, dtype=dtype), None),
        q_norm=norm,
        k_norm=norm,
        num_heads=1,
        num_kv_heads=1,
        head_dim=4,
        attn_output_gate=True,
    )


def _cos_sin(op, index=0):
    return op.call_args_list[index].kwargs["cos_sin"]


class TestPrefillMropeRows(CustomTestCase):
    def _run(self, calls):
        from sglang.srt.models import qwen3_5

        op = MagicMock(return_value=("q", "k", "v", "gate"))
        with patch.object(qwen3_5, "split_qkv_rmsnorm_mrope", op, create=True):
            for layer, positions in calls:
                hidden = torch.zeros(positions.shape[-1], 4)
                qwen3_5.Qwen3_5AttentionDecoderLayer.forward_prepare_npu_prefill(
                    layer, positions, hidden
                )
        return op

    def test_refresh_layer_shares_rows_with_later_layers(self):
        cache = torch.arange(64, dtype=torch.bfloat16).reshape(16, 4)
        rotary = SimpleNamespace(
            cos_sin_cache=cache,
            mrope_section=[1, 1, 1],
            mrope_interleaved=True,
            rotary_dim=4,
        )
        first = _layer(cache, refreshes=True, rotary=rotary)
        second = _layer(cache, refreshes=False, rotary=rotary)
        positions = torch.arange(5).unsqueeze(0).repeat(3, 1)
        other_positions = positions.clone()

        op = self._run(
            [
                (first, positions),
                (second, positions),
                (second, other_positions),
                (first, other_positions),
            ]
        )

        self.assertIs(_cos_sin(op, 0), _cos_sin(op, 1))
        self.assertIsNot(_cos_sin(op, 1), _cos_sin(op, 2))
        self.assertIsNot(_cos_sin(op, 2), _cos_sin(op, 3))
        torch.testing.assert_close(_cos_sin(op, 0), cache[positions])
        torch.testing.assert_close(_cos_sin(op, 2), cache[other_positions])
        self.assertTrue(_cos_sin(op, 0).is_contiguous())

    def test_one_dimensional_positions_expand_and_share(self):
        cache = torch.arange(64, dtype=torch.bfloat16).reshape(16, 4)
        rotary = SimpleNamespace(
            cos_sin_cache=cache,
            mrope_section=[1, 1, 1],
            mrope_interleaved=True,
            rotary_dim=4,
        )
        first = _layer(cache, refreshes=True, rotary=rotary)
        second = _layer(cache, refreshes=False, rotary=rotary)
        positions = torch.tensor([1, 4, 2], dtype=torch.int64)

        op = self._run([(first, positions), (second, positions)])

        self.assertIs(_cos_sin(op, 0), _cos_sin(op, 1))
        self.assertEqual(_cos_sin(op, 0).shape, (3, 3, 4))
        torch.testing.assert_close(_cos_sin(op, 0), cache[positions.expand(3, -1)])

    def test_later_layer_with_other_cache_gathers_its_own_rows(self):
        cache = torch.arange(64, dtype=torch.bfloat16).reshape(16, 4)
        other_cache = cache + 1
        positions = torch.arange(4).unsqueeze(0).repeat(3, 1)
        op = self._run(
            [
                (_layer(cache, refreshes=True), positions),
                (_layer(other_cache, refreshes=False), positions),
            ]
        )

        self.assertIsNot(_cos_sin(op, 0), _cos_sin(op, 1))
        torch.testing.assert_close(_cos_sin(op, 0), cache[positions])
        torch.testing.assert_close(_cos_sin(op, 1), other_cache[positions])


if __name__ == "__main__":
    unittest.main()
