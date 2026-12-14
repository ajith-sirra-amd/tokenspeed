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

"""Fork-only paired MoE row-tile timings; not an end-to-end performance claim."""

import argparse
import json
import random
import statistics
import sys
from functools import partial
from itertools import product
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "tokenspeed-kernel/test"))
sys.path.insert(0, str(Path.cwd() / "tokenspeed-kernel/test/amd/gfx950/ops/moe"))
from test_gluon_minimax_mxfp8 import ExpertBank, _plan
from tokenspeed_kernel.ops.moe import moe_process_weights
from tokenspeed_kernel.ops.quantization import quantize_mxfp8
from tokenspeed_kernel_amd.ops.gfx950.moe.fp16.moe_align_device import (
    moe_align_block_size_device,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp8 import (
    launch_gluon_mxfp8_precomputed_moe_apply_combine_gfx950 as combine,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp8 import (
    launch_gluon_mxfp8_precomputed_moe_apply_gfx950 as project,
)


def apply_tile(x, bank, ids, weights, block_m, block_n, block_k):
    sorted_ids, experts, _, valid = moe_align_block_size_device(
        ids, weights, 128, block_m
    )
    q, scales = quantize_mxfp8(x, solution="triton")
    common = dict(
        tokens=x.shape[0],
        top_k=ids.shape[1],
        alpha=bank.swiglu_arg.alpha,
        beta=bank.swiglu_beta,
        limit=bank.swiglu_arg.limit,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )
    activated = project(
        q,
        scales,
        bank.w13_weight,
        bank.w13_weight_scale,
        sorted_ids,
        experts,
        valid,
        gate_up=True,
        **common
    )
    q, scales = quantize_mxfp8(activated, solution="triton")
    down = project(
        q,
        scales,
        bank.w2_weight,
        bank.w2_weight_scale,
        sorted_ids,
        experts,
        valid,
        gate_up=False,
        **common
    )
    return combine(down, ids, weights, experts=128)


def timed_graph(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    samples = []
    for _ in range(5):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        start.record()
        for _ in range(40):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 40)
    del output, graph
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    torch.manual_seed(7219)
    for tp, width in [(4, 768), (8, 384)]:
        bank = ExpertBank(128, 6144, width)
        moe_process_weights(_plan(6144, width, 128), bank)
        for top_k in (4, 8):
            for tokens in (8, 64, 512):
                x = torch.randn(tokens, 6144, device="cuda", dtype=torch.bfloat16) * 0.1
                ids = (
                    torch.rand(tokens, 128, device="cuda")
                    .topk(top_k, dim=-1)
                    .indices.int()
                )
                weights = torch.rand(tokens, top_k, device="cuda")
                weights /= weights.sum(dim=-1, keepdim=True)
                baseline_config = (32, 128, 128)
                baseline = apply_tile(x, bank, ids, weights, *baseline_config)
                configs = list(product((16, 32), (64, 128, 256), (128, 256, 512)))
                random.Random(7219 + tp + tokens + top_k).shuffle(configs)
                candidates = []
                for config in configs:
                    candidate = apply_tile(x, bank, ids, weights, *config)
                    error = (
                        torch.linalg.vector_norm(candidate.float() - baseline.float())
                        / torch.linalg.vector_norm(baseline.float())
                    ).item()
                    assert error < 0.01, (config, error)
                    samples = timed_graph(
                        partial(apply_tile, x, bank, ids, weights, *config)
                    )
                    candidates.append(
                        dict(
                            config=config,
                            normalized_rms_error=error,
                            samples_ms=samples,
                        )
                    )
                selected = min(
                    candidates, key=lambda c: statistics.median(c["samples_ms"])
                )
                # Remeasure baseline and selected config after the exploratory sweep.
                baseline_samples = timed_graph(
                    partial(apply_tile, x, bank, ids, weights, *baseline_config)
                )
                selected_samples = timed_graph(
                    partial(apply_tile, x, bank, ids, weights, *selected["config"])
                )
                row = dict(
                    tp=tp,
                    tokens=tokens,
                    top_k=top_k,
                    normalized_rms_error=selected["normalized_rms_error"],
                    baseline_ms=baseline_samples,
                    candidate_ms=selected_samples,
                    speedup=statistics.median(baseline_samples)
                    / statistics.median(selected_samples),
                    selected_config=selected["config"],
                    candidates=candidates,
                )
                cases.append(row)
                checkpoint = args.output.with_suffix(".tmp")
                checkpoint.write_text(
                    json.dumps(
                        dict(scope="paired kernel-only timings", cases=cases), indent=2
                    )
                    + "\n"
                )
                checkpoint.replace(args.output)
                print(
                    json.dumps({k: v for k, v in row.items() if k != "candidates"}),
                    flush=True,
                )
        del bank
        torch.cuda.empty_cache()
    args.output.write_text(
        json.dumps(dict(scope="paired kernel-only timings", cases=cases), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
