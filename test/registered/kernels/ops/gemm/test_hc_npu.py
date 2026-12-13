"""NPU HC normalization, mixing and residual injection."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.hyperconnection import GatedResidual, HyperConnectionConfig
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")
pytestmark = pytest.mark.skipif(not is_npu(), reason="NPU is required")


@pytest.mark.parametrize(
    "rows,capture,use_combine",
    [
        pytest.param(1, True, True, id="qwen3.8-flash-next-decode-t1-graph"),
        pytest.param(4, False, False, id="qwen3.8-flash-next-verify-t4-final-mix"),
        pytest.param(16, False, True, id="qwen3.8-flash-next-prefill-t16"),
    ],
)
@torch.no_grad()
def test_hc_outputs(rows, capture, use_combine):
    torch.manual_seed(17)
    # HC width stays 4 * 2560 on every TP rank.
    module = GatedResidual(
        HyperConnectionConfig(
            hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
        ),
        use_combine=use_combine,
    ).to(device="npu", dtype=torch.bfloat16)
    module.hc_norm.weight.normal_(std=0.1)
    x = torch.randn(rows, 10240, dtype=torch.bfloat16, device="npu")
    block = torch.randn(rows, 2560, dtype=x.dtype, device=x.device)

    def forward():
        mixed, residual = module.mix(x)
        return mixed, module.combine(block, residual) if use_combine else None

    for _ in range(2):
        forward()
    graph = None
    if capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual_mix, actual_combine = forward()

    for step in range(2 if capture else 1):
        if step:
            x.mul_(-0.5)
            block.add_(0.25)
        if graph is None:
            actual_mix, actual_combine = forward()
        else:
            graph.replay()
            torch.npu.synchronize()

        grouped = x.cpu().float().reshape(rows, 4, 2560)
        normalized = grouped * torch.rsqrt(
            grouped.square().mean(-1, keepdim=True) + 1e-6
        )
        normalized = normalized.flatten(1) * (1 + module.hc_norm.weight.cpu().float())
        down = F.linear(normalized, module.input_mix_weight_down.weight.cpu().float())
        gates = F.linear(
            F.silu(down / 4), module.input_mix_weight_up.weight.cpu().float()
        )
        expected_mix = (normalized * gates.sigmoid()).reshape(rows, 4, 2560).mean(1)
        torch.testing.assert_close(
            actual_mix.cpu().float(), expected_mix, atol=2e-2, rtol=2e-2
        )
        if use_combine:
            gates = (
                2
                * (
                    F.linear(
                        normalized, module.block_inject_weight.weight.cpu().float()
                    )
                    / 4
                ).sigmoid()
            )
            expected_combine = (
                grouped + gates[..., None] * block.cpu().float()[:, None, :]
            )
            torch.testing.assert_close(
                actual_combine.cpu().float(),
                expected_combine.flatten(1),
                atol=2e-2,
                rtol=2e-2,
            )


@pytest.mark.parametrize("rows,enabled", [(1, True), (2, True), (3, True), (1, False)])
@torch.no_grad()
def test_verify_inject_replay(rows, enabled):
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.models.qwen4_exp import Qwen4ExpLayerExtensionMixin

    if not is_npu_arch35():
        pytest.skip("Projection overlap requires arch35")

    from sgl_kernel_npu.operators.hyper_conn import hc_apply_inject

    torch.manual_seed(18)
    connection = GatedResidual(
        HyperConnectionConfig(
            hidden_size=2560, hc_lowrank=320, hc_per_branch_norm=True
        ),
        use_combine=True,
    ).to(device="npu", dtype=torch.bfloat16)
    connection.hc_norm.weight.normal_(std=0.1)
    layer = Qwen4ExpLayerExtensionMixin()
    layer._overlap_inject = enabled
    layer._inject_op = hc_apply_inject
    x = torch.randn(rows, 10240, dtype=torch.bfloat16, device="npu")
    block = torch.randn(rows, 2560, dtype=x.dtype, device=x.device)

    def forward():
        _, residuals = layer._mix_with_inject(connection, x, None)
        # Only one and two local rows are scheduled on the side stream.
        assert (residuals[2] is not None) == (enabled and rows <= 2)
        if residuals[2] is None:
            return connection.combine(block, residuals)
        return layer._apply_inject(block, residuals)

    for _ in range(3):
        forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = forward()
    for step in range(3):
        if step:
            x.mul_(-0.5)
            block.add_(0.25)
            connection.block_inject_weight.weight.neg_()
        graph.replay()
        torch.npu.synchronize()
        _, state = connection.mix(x)
        expected = connection.combine(block, state)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
