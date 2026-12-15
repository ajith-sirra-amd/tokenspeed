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

"""Compare the experimental native-conversion scorer with the portable scorer.

One GPU, identical quantized cache bytes, five alternating graph timing rounds,
and at least 512 MiB of rotating cache addresses. This is not serving TPS.
"""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _decode_block_score_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.indexer import (
    launch_gluon_msa_nvfp4_decode_scores_gfx950,
)


def portable(query, cache, scores, table, lens, width, chunks):
    _decode_block_score_kernel[(lens.numel(), chunks)](
        query,
        cache,
        scores,
        table,
        lens,
        num_index_heads=query.shape[1],
        scale=query.shape[2] ** -0.5,
        init_blocks=0,
        local_blocks=1,
        decode_query_len=width,
        max_blocks=table.shape[1],
        num_chunks=chunks,
        partition_by_visible_blocks=True,
        stride_q_n=query.stride(0),
        stride_q_h=query.stride(1),
        stride_q_d=query.stride(2),
        stride_k_page=cache.stride(0),
        stride_k_pos=cache.stride(1),
        stride_k_d=cache.stride(2),
        stride_s_n=scores.stride(0),
        stride_s_h=scores.stride(1),
        stride_s_b=scores.stride(2),
        stride_bt_b=table.stride(0),
        head_dim=query.shape[2],
        FP4=True,
        BLOCK_Q=triton.next_power_of_2(width),
        BLOCK_K=128,
        num_warps=4,
        num_stages=2,
    )


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    return graph


def measure(graph, rotations):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
        enable_timing=True
    )
    start.record()
    for _ in range(10):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / (10 * rotations)


def run_case(context, batch):
    width, dim, heads = 8, 128, 1
    pages = context // 128
    torch.manual_seed(71)
    values = torch.randn(batch * pages, 128, dim, dtype=torch.bfloat16, device="cuda")
    data, scales = torch_quantize_fp4_kv(values)
    base = torch.cat((data, scales), -1).contiguous()
    del values, data, scales
    rotations = math.ceil(512 * 1024**2 / base.numel())
    caches = [base.clone() for _ in range(rotations)]
    query = torch.randn(batch * width, heads, dim, dtype=torch.bfloat16, device="cuda")
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    lens = torch.full((batch,), context, dtype=torch.int32, device="cuda")
    configs = [("portable", 64), ("gluon", 64), ("gluon", 128), ("gluon", 256)]
    scores = {
        c: torch.full((batch * width, heads, pages), -torch.inf, device="cuda")
        for c in configs
    }

    def launch(config, cache):
        backend, chunks = config
        if backend == "portable":
            portable(query, cache, scores[config], table, lens, width, chunks)
        else:
            launch_gluon_msa_nvfp4_decode_scores_gfx950(
                query,
                cache,
                scores[config],
                table,
                lens,
                decode_query_len=width,
                scale=dim**-0.5,
                init_blocks=0,
                local_blocks=1,
                chunks=chunks,
            )

    # Compare real scores before timing. CPU reference, codec and graph edge
    # cases must also have passed in the preceding pytest step.
    for config in configs:
        launch(config, base)
    for config in configs[1:]:
        torch.testing.assert_close(
            scores[config], scores[configs[0]], rtol=2e-5, atol=2e-5
        )
    graphs = {}
    for config in configs:

        def wave(config=config):
            for cache in caches:
                launch(config, cache)

        graphs[config] = capture(wave)
    samples = {c: [] for c in configs}
    for n in range(5):
        for config in configs if n % 2 == 0 else configs[::-1]:
            samples[config].append(measure(graphs[config], rotations))
    baseline = statistics.median(samples[configs[0]])
    return {
        "context": context,
        "batch": batch,
        "query_width": width,
        "heads": heads,
        "rotation_count": rotations,
        "rotation_bytes": rotations * base.numel(),
        "candidates": [
            {
                "backend": c[0],
                "chunks": c[1],
                "median_ms": statistics.median(samples[c]),
                "samples_ms": samples[c],
                "latency_reduction_percent": 100
                * (1 - statistics.median(samples[c]) / baseline),
            }
            for c in configs
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or "MI355" not in torch.cuda.get_device_name():
        raise RuntimeError("This performance probe requires MI355X")
    report = {
        "source_sha": os.environ["GITHUB_SHA"],
        "gpu": torch.cuda.get_device_name(),
        "scope": __doc__,
        "complete": False,
        "cases": [],
    }
    for context, batch in [
        (8192, 1),
        (8192, 16),
        (131072, 1),
        (131072, 8),
        (131072, 16),
    ]:
        result = run_case(context, batch)
        report["cases"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        torch.cuda.empty_cache()
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
