"""mRoPE positions of a speculative forward when a ragged target verify packs a
different number of tokens per request."""

import sys
import types

import pytest
import torch

from sglang.srt.managers.req_types import MultimodalInputs
from sglang.srt.model_executor import forward_batch_info
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CPU = types.SimpleNamespace(device=torch.device("cpu"))


def _mrope_positions(*, positions, mm_inputs, verify_lens=None):
    layout = (
        None
        if verify_lens is None
        else RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=verify_lens,
            device=torch.device("cpu"),
            grid=[positions.numel()],
        )
    )
    forward_batch = types.SimpleNamespace(
        seq_lens=torch.zeros(len(mm_inputs)), ragged_verify_layout=layout
    )
    batch = types.SimpleNamespace(
        multimodal_inputs=mm_inputs,
        spec_info=types.SimpleNamespace(positions=positions),
    )
    ForwardBatch.compute_spec_mrope_positions(forward_batch, _CPU, batch)
    return forward_batch.mrope_positions


def _image(delta):
    return types.SimpleNamespace(mrope_position_delta=torch.tensor([[delta]]))


def test_text_only_ragged_verify():
    positions = torch.tensor([10, 11, 12, 20, 30, 31, 32])
    mrope = _mrope_positions(
        positions=positions, mm_inputs=[None, None, None], verify_lens=[3, 1, 3]
    )
    assert mrope.shape == (3, 7)
    assert (mrope == positions).all()


def test_multimodal_ragged_verify_adds_each_requests_delta():
    positions = torch.tensor([10, 11, 20, 30, 31, 32, 0, 0])
    mrope = _mrope_positions(
        positions=positions,
        mm_inputs=[_image(-4), None, _image(9)],
        verify_lens=[2, 1, 3],
    )
    expected = torch.tensor([6, 7, 20, 39, 40, 41, 0, 0])
    assert (mrope == expected).all()


def test_single_image_chain_reuses_device_delta(monkeypatch):
    monkeypatch.setattr(forward_batch_info, "_is_npu", True)
    image = MultimodalInputs(mm_items=[], mrope_position_delta=torch.tensor([[-7]]))
    other = MultimodalInputs(mm_items=[], mrope_position_delta=torch.tensor([[3]]))
    for request, shift in ((image, -7), (other, 3), (image, -7)):
        for width in (1, 4, 8):
            positions = torch.arange(19, 19 + width, dtype=torch.int32)
            prev = request.mrope_position_delta_device_cache
            result = _mrope_positions(positions=positions, mm_inputs=[request])
            expected = (positions.long() + shift).repeat(3, 1)
            torch.testing.assert_close(result, expected)
            assert result.is_contiguous()
            assert request.mrope_position_delta_device_cache is not None
            if prev is not None:
                assert request.mrope_position_delta_device_cache is prev
            # The draft loop updates the three position axes in place.
            result.add_(1)
            torch.testing.assert_close(result, expected + 1)


def test_single_image_ragged_padding_keeps_zero_delta(monkeypatch):
    monkeypatch.setattr(forward_batch_info, "_is_npu", True)
    image = MultimodalInputs(mm_items=[], mrope_position_delta=torch.tensor([[-3]]))
    result = _mrope_positions(
        positions=torch.tensor([10, 11, 0, 0]), mm_inputs=[image], verify_lens=[2]
    )
    torch.testing.assert_close(result, torch.tensor([7, 8, 0, 0]).repeat(3, 1))
    assert image.mrope_position_delta_device_cache is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
