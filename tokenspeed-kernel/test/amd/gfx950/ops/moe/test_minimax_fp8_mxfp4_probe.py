# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Nonzero arithmetic probe; this does not register a serving provider."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.numerics.torch.moe import DequantizedExperts, torch_moe_experts
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from utils import assert_no_triton_compile, is_cdna4, make_mxfp4_moe_weights

if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.gemm_api import (
    gluon_mxfp_ragged_matmul,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.moe import _swiglu_activation
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.quantize import fp8_quantize
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.fused.routing import (
    gluon_precomputed_topk_fused_route,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.weight_preprocess import (
    preprocess_gluon_mxfp4_gfx950_moe_weights,
)


class ExpertBank(torch.nn.Module):
    def __init__(self, raw, *, input_scale: float, intermediate_scale: float):
        super().__init__()
        self.experts = raw["w13_weight"].shape[0]
        self.w13_input_layout = "interleaved"
        self.w13_weight = torch.nn.Parameter(
            raw["w13_weight"].clone(), requires_grad=False
        )
        self.w2_weight = torch.nn.Parameter(
            raw["w2_weight"].clone(), requires_grad=False
        )
        self.w13_weight_scale = torch.nn.Parameter(
            raw["w13_scale"].clone(), requires_grad=False
        )
        self.w2_weight_scale = torch.nn.Parameter(
            raw["w2_scale"].clone(), requires_grad=False
        )
        self.w13_input_scale = torch.nn.Parameter(
            torch.full((1,), input_scale, device="cuda"), requires_grad=False
        )
        self.w2_input_scale = torch.nn.Parameter(
            torch.full((1,), intermediate_scale, device="cuda"), requires_grad=False
        )
        self.w13_act_scale = None
        self.w2_act_scale = None
        self.w13_weight_triton_tensor = None
        self.w2_weight_triton_tensor = None
        self.w13_precision_config = None
        self.w2_precision_config = None
        preprocess_gluon_mxfp4_gfx950_moe_weights({}, self, preshuffle=True)


def candidate(x, bank, weights, ids):
    """Compose existing FP8/MXFP4 GEMMs with the supplied routes, without rerouting."""
    ragged, gather, scatter, gates = gluon_precomputed_topk_fused_route(
        weights, ids, bank.experts, dtype=torch.float32
    )
    quantized = fp8_quantize(x, bank.w13_act_scale)
    intermediate = gluon_mxfp_ragged_matmul(
        quantized,
        bank.w13_weight_triton_tensor,
        None,
        w_mx_scale=bank.w13_precision_config.b_mx_scale,
        x_global_scale=bank.w13_act_scale,
        out_dtype=torch.bfloat16,
        a_ragged_metadata=ragged,
        gather_indx=gather,
        fused_activation=_swiglu_activation(1.702, 7.0, 1.0),
        out_quant_scale=bank.w2_act_scale,
    )
    return gluon_mxfp_ragged_matmul(
        intermediate,
        bank.w2_weight_triton_tensor,
        None,
        w_mx_scale=bank.w2_precision_config.b_mx_scale,
        x_global_scale=bank.w2_act_scale,
        out_dtype=torch.bfloat16,
        a_ragged_metadata=ragged,
        scatter_indx=scatter,
        gammas=gates,
        n_tokens=x.shape[0],
        n_expts_act=ids.shape[1],
    )


def reference(x, raw, weights, ids, *, input_scale, intermediate_scale):
    def quantize(values, scale):
        return (values.float() / scale).clamp(-448, 448).to(
            torch.float8_e4m3fn
        ).float() * scale

    def activation(projected):
        gate = projected[:, 0::2].clamp(max=7.0)
        up = projected[:, 1::2].clamp(min=-7.0, max=7.0)
        return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)

    return torch_moe_experts(
        x,
        DequantizedExperts(dequantize_mxfp4, raw["w13_weight"], raw["w13_scale"]),
        DequantizedExperts(dequantize_mxfp4, raw["w2_weight"], raw["w2_scale"]),
        ids,
        weights,
        activation=activation,
        w13_bias=None,
        w2_bias=None,
        quantize_input=lambda values: quantize(values, input_scale),
        quantize_intermediate=lambda values: quantize(values, intermediate_scale),
        round_expert_output=torch.Tensor.bfloat16,
        first_expert=0,
    ).bfloat16()


def assert_arithmetic(actual, expected):
    assert torch.isfinite(actual).all()
    magnitude = expected.float().square().mean().sqrt()
    assert magnitude.item() > 1e-6, "Zero weights/output cannot validate arithmetic"
    normalized_error = (
        actual.float() - expected.float()
    ).square().mean().sqrt() / magnitude
    print(f"FP8/MXFP4 normalized RMS error: {normalized_error.item():.8f}")
    # FP8 rounding near bin boundaries amplifies small GEMM/activation changes.
    # This bound still rejects missing projections, routes or activation scales.
    assert normalized_error.item() < 0.035


@pytest.mark.parametrize(
    "experts,hidden,intermediate,tokens",
    [
        (8, 256, 256, 4),
        (8, 256, 256, 33),
        (128, 6144, 768, 256),
        (128, 6144, 384, 32),
        (128, 6144, 768, 1024),
    ],
    ids=("small_decode", "small_prefill", "tp4_decode", "tp8_decode", "tp4_prefill"),
)
@pytest.mark.parametrize(
    "input_scale,intermediate_scale", [(1.0, 1.0), (0.25, 0.5)], ids=("unit", "scaled")
)
def test_nonzero_experts_and_changed_graph(
    experts, hidden, intermediate, tokens, input_scale, intermediate_scale
):
    generator = torch.Generator(device="cuda").manual_seed(20261207)
    raw = make_mxfp4_moe_weights(
        experts, hidden, intermediate, generator, scale_range=(120, 123)
    )
    bank = ExpertBank(
        raw, input_scale=input_scale, intermediate_scale=intermediate_scale
    )
    x = torch.randn(
        tokens, hidden, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    ids = (
        (
            torch.arange(tokens, device="cuda")[:, None]
            + 7 * torch.arange(4, device="cuda")
        )
        % experts
    ).int()
    weights = torch.rand(tokens, 4, device="cuda", generator=generator)
    weights /= weights.sum(dim=-1, keepdim=True)
    actual = candidate(x, bank, weights, ids)
    expected = reference(
        x,
        raw,
        weights,
        ids,
        input_scale=input_scale,
        intermediate_scale=intermediate_scale,
    )
    assert_arithmetic(actual, expected)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = candidate(x, bank, weights, ids)
    for cycle in range(3):
        x.copy_(
            torch.randn(x.shape, device="cuda", dtype=x.dtype, generator=generator)
            * (0.2 if cycle == 0 else 2.0)
        )
        ids.copy_((ids + 11) % experts)
        weights.copy_(torch.rand(weights.shape, device="cuda", generator=generator))
        weights /= weights.sum(dim=-1, keepdim=True)
        # Supplied route weights must not be silently renormalized.
        if cycle == 1:
            weights.mul_(1.7)
        with assert_no_triton_compile():
            actual = candidate(x, bank, weights, ids)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, actual, rtol=0, atol=0)
        expected = reference(
            x,
            raw,
            weights,
            ids,
            input_scale=input_scale,
            intermediate_scale=intermediate_scale,
        )
        assert_arithmetic(captured, expected)
