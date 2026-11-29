from types import SimpleNamespace

import pytest
import torch
from sgl_kernel_npu.operators.activation import fused_sigmoid_mul_broadcast

from sglang.srt.hardware_backend.npu.moe.qwen_shared_overlap import (
    staged_shared_forward,
)


@pytest.mark.parametrize(
    "invoke_hooks,fail", [(True, False), (False, False), (True, True)]
)
def test_staged_shared_expert(invoke_hooks, fail):
    torch.manual_seed(17)

    def values(*shape):
        return (torch.randn(*shape) / 32).bfloat16().npu()

    hidden = values(13, 2560)
    gate_up, down, gate = values(2560, 32), values(32, 2560), values(2560, 1)
    mlp = SimpleNamespace(
        gate_up_proj=lambda x: (x @ gate_up, None),
        act_fn=torch.nn.functional.silu,
        down_proj=lambda x: (x @ down, None),
    )
    callbacks = {}

    def register(stage, callback):
        callbacks[stage] = callback
        return SimpleNamespace(remove=lambda: callbacks.pop(stage))

    class Experts:
        dispatcher = SimpleNamespace(
            register_post_dispatch_hook=lambda cb: register("dispatch", cb),
            register_pre_combine_hook=lambda cb: register("combine", cb),
        )

        def __call__(self, hidden_states, topk_output):
            if invoke_hooks:
                callbacks["dispatch"]()
            if fail:
                raise RuntimeError("routed failure")
            if invoke_hooks:
                callbacks["combine"]()
            return hidden_states * 2

    block = SimpleNamespace(
        shared_expert=mlp,
        shared_expert_gate=lambda x: x @ gate,
        topk=lambda *_: None,
        experts=Experts(),
    )
    if fail:
        with pytest.raises(RuntimeError, match="routed failure"):
            staged_shared_forward(block, hidden, None)
    else:
        expected = hidden * 2 + fused_sigmoid_mul_broadcast(
            torch.nn.functional.silu(hidden @ gate_up) @ down, hidden @ gate
        )
        actual = staged_shared_forward(block, hidden, None)
        assert torch.equal(actual, expected)
    assert not callbacks
