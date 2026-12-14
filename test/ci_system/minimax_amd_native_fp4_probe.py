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

"""Compare native FP4 and current MXFP8 expert execution at MiniMax TP shapes.

Weights represent identical E2M1 values and E8M0 scales in both providers.
Activation quantization differs: MXFP4 versus MXFP8. These isolated warm-cache
latencies do not establish full-model accuracy or serving throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from tokenspeed_kernel.numerics.torch.activation import swiglu
from tokenspeed_kernel.numerics.torch.moe import torch_moe_experts
from tokenspeed_kernel.numerics.torch.quantization import (
    dequantize_mxfp4,
    fake_quantize_mxfp4_even,
)
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.thirdparty.aiter.mxfp8 import (
    AiterMxfp8Weights,
    apply_mxfp8_experts,
)


@dataclass(frozen=True)
class SwiGLU:
    alpha: float
    limit: float


class ExpertBank(torch.nn.Module):
    def __init__(self, packed13, scales13, packed2, scales2):
        super().__init__()
        self.w13_input_layout = "concatenated"
        self.top_k = 4
        self.ep_size = 1
        self.swiglu_arg = SwiGLU(1.702, 7.0)
        self.swiglu_beta = 1.0
        self._moe_backend_state = None
        self.w13_weight = torch.nn.Parameter(packed13, requires_grad=False)
        self.w13_weight_scale = torch.nn.Parameter(scales13, requires_grad=False)
        self.w2_weight = torch.nn.Parameter(packed2, requires_grad=False)
        self.w2_weight_scale = torch.nn.Parameter(scales2, requires_grad=False)


def expand_codes(packed):
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
    )
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return values[nibbles.long()].to(torch.float8_e4m3fn)


def graph_call(call):
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(output).all(), "Expert output contains NaN or infinity"
    return graph, output


def time_pair(native, baseline):
    samples = {"native_fp4": [], "aiter_mxfp8": []}
    graphs = {"native_fp4": native, "aiter_mxfp8": baseline}
    for trial in range(5):
        order = ("native_fp4", "aiter_mxfp8")
        if trial % 2:
            order = order[::-1]
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                graphs[name].replay()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) / 20)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(341)
    cases = []
    for tp in (4, 8):
        experts, hidden, inter = 128, 6144, 3072 // tp
        packed13 = torch.randint(
            0, 256, (experts, 2 * inter, hidden // 2), device="cuda", dtype=torch.uint8
        )
        packed2 = torch.randint(
            0, 256, (experts, hidden, inter // 2), device="cuda", dtype=torch.uint8
        )
        scales13 = torch.randint(
            118,
            124,
            (experts, 2 * inter, hidden // 32),
            device="cuda",
            dtype=torch.uint8,
        )
        scales2 = torch.randint(
            118, 124, (experts, hidden, inter // 32), device="cuda", dtype=torch.uint8
        )
        reference13 = dequantize_mxfp4(packed13, scales13)
        reference2 = dequantize_mxfp4(packed2, scales2)
        baseline = AiterMxfp8Weights(
            shuffle_weight(expand_codes(packed13), is_guinterleave=True, gate_up=True),
            shuffle_weight(expand_codes(packed2), is_guinterleave=True, gate_up=False),
            shuffle_scale(
                scales13.reshape(-1, scales13.shape[-1]),
                experts,
                is_guinterleave=True,
                gate_up=True,
            ),
            shuffle_scale(scales2.reshape(-1, scales2.shape[-1])),
            7.0,
        )
        bank = ExpertBank(packed13, scales13, packed2, scales2)
        plan = moe_plan(
            "mxfp4",
            input_dtype=torch.bfloat16,
            activation="swiglu",
            routing_mode="precomputed_topk",
            ep_size=1,
            ispp=inter,
            hidden=hidden,
            num_experts=experts,
            top_k=4,
            swiglu_form="generalized",
            activation_clamped=True,
            internal_activation_dtype="mxfp4",
            expert_id_repeats=False,
            fast_math=False,
            combine_order="rank",
            features=frozenset(),
            solution=None,
        )
        assert plan["apply_kernel_name"] == "gluon_mxfp4_a4w4_moe_apply_gfx950", plan
        moe_process_weights(plan, bank)
        for tokens in (1, 16, 64, 2048):
            x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda")
            ids = (
                torch.rand(tokens, experts, device="cuda").topk(4, dim=-1).indices.int()
            )
            routes = torch.randn(tokens, 4, device="cuda").softmax(-1)

            def native_call():
                return moe_apply(plan, x, bank, None, topk_weights=routes, topk_ids=ids)

            native_graph, native_out = graph_call(native_call)
            baseline_graph, baseline_out = graph_call(
                lambda: apply_mxfp8_experts(x, baseline, routes, ids)
            )
            reference_error = None
            if tokens <= 16:
                reference = torch_moe_experts(
                    x,
                    reference13,
                    reference2,
                    ids,
                    routes,
                    activation=lambda p: swiglu(
                        p.bfloat16(), alpha=1.702, limit=7.0, beta=1.0
                    ).bfloat16(),
                    w13_bias=None,
                    w2_bias=None,
                    quantize_input=fake_quantize_mxfp4_even,
                    quantize_intermediate=fake_quantize_mxfp4_even,
                    round_expert_output=torch.Tensor.bfloat16,
                    first_expert=0,
                )
                reference_error = (
                    (native_out.float() - reference).norm() / reference.norm()
                ).item()
                assert reference_error < 0.01, reference_error
            samples = time_pair(native_graph, baseline_graph)
            native_ms, baseline_ms = (
                statistics.median(samples[k]) for k in ("native_fp4", "aiter_mxfp8")
            )
            case = dict(
                tp_shape=tp,
                tokens=tokens,
                hidden=hidden,
                intermediate=inter,
                experts=experts,
                top_k=4,
                samples_ms=samples,
                native_fp4_ms=native_ms,
                aiter_mxfp8_ms=baseline_ms,
                latency_reduction_percent=100 * (1 - native_ms / baseline_ms),
                native_reference_relative_l2=reference_error,
                activation_precision_difference_relative_l2=(
                    (native_out.float() - baseline_out.float()).norm()
                    / baseline_out.float().norm()
                ).item(),
            )
            cases.append(case)
            print(json.dumps(case), flush=True)
            args.output.write_text(
                json.dumps(
                    {
                        "source_sha": os.environ["GITHUB_SHA"],
                        "gpu": torch.cuda.get_device_name(),
                        "scope": __doc__,
                        "cases": cases,
                    },
                    indent=2,
                )
                + "\n"
            )
            del native_graph, baseline_graph, native_out, baseline_out
        del bank, baseline, reference13, reference2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
