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

"""Sweep launch geometry of the existing NVFP4 index decode scorer on MI355X.

This is an isolated warm-cache experiment. Candidate scores must remain bitwise
identical to the production launch, including changed-length graph replay.
No production dispatch settings are changed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
from pathlib import Path

import torch
from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _decode_block_score_kernel,
)

BASELINE = (64, 4, 2)
CANDIDATES = list(itertools.product((32, 64, 128, 256), (4, 8), (1, 2)))


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 20


def run_case(context, batch, query_len):
    torch.manual_seed(342)
    dim, heads, page_size = 128, 1, 128
    pages = context // page_size
    values = torch.randn(batch * context, dim, device="cuda", dtype=torch.bfloat16)
    payload, scales = torch_quantize_fp4_kv(values)
    cache = torch.cat((payload, scales), -1).view(batch * pages, page_size, -1)
    del values, payload, scales
    table = torch.arange(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    seq = torch.full((batch,), context, device="cuda", dtype=torch.int32)
    query = torch.randn(
        batch * query_len, heads, dim, device="cuda", dtype=torch.bfloat16
    )
    outputs = {
        config: torch.full(
            (batch * query_len, heads, pages),
            -torch.inf,
            device="cuda",
            dtype=torch.float32,
        )
        for config in CANDIDATES
    }

    def call(config):
        chunks, warps, stages = config
        scores = outputs[config]
        _decode_block_score_kernel[(batch, chunks)](
            query,
            cache,
            scores,
            table,
            seq,
            num_index_heads=heads,
            scale=dim**-0.5,
            init_blocks=0,
            local_blocks=1,
            decode_query_len=query_len,
            max_blocks=pages,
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
            head_dim=dim,
            FP4=True,
            BLOCK_Q=query_len,
            BLOCK_K=page_size,
            num_warps=warps,
            num_stages=stages,
        )

    graphs = {
        config: capture(lambda config=config: call(config)) for config in CANDIDATES
    }
    valid = set(CANDIDATES)
    # Check ordinary lengths, shorter ragged lengths, and reuse after restoring
    # the original lengths. Reset untouched score columns before each replay.
    for changed in (False, True, False):
        seq.copy_(
            context
            - (torch.arange(batch, device="cuda", dtype=torch.int32) % 4 + 1) * 129
            if changed
            else torch.full_like(seq, context)
        )
        for config in CANDIDATES:
            outputs[config].fill_(-torch.inf)
            graphs[config].replay()
        torch.cuda.synchronize()
        reference = outputs[BASELINE]
        for config in CANDIDATES:
            if not torch.equal(outputs[config], reference):
                valid.discard(config)
    if BASELINE not in valid:
        raise ValueError("The production baseline failed its own comparison")
    samples = {config: [] for config in CANDIDATES if config in valid}
    for round_index in range(5):
        order = list(samples)
        if round_index % 2:
            order.reverse()
        for config in order:
            samples[config].append(measure(graphs[config]))
    baseline_ms = statistics.median(samples[BASELINE])
    candidates = []
    for config in CANDIDATES:
        row = dict(
            chunks=config[0],
            warps=config[1],
            stages=config[2],
            bitwise_equal=config in valid,
        )
        if config in valid:
            ms = statistics.median(samples[config])
            row.update(
                samples_ms=samples[config],
                median_ms=ms,
                latency_reduction_percent=100 * (1 - ms / baseline_ms),
            )
        candidates.append(row)
    return dict(
        context=context,
        batch=batch,
        query_len=query_len,
        cache_bytes=cache.numel(),
        baseline_ms=baseline_ms,
        candidates=candidates,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or "MI355" not in torch.cuda.get_device_name():
        raise RuntimeError("This experiment requires MI355X")
    report = dict(
        source_sha=os.environ["GITHUB_SHA"],
        gpu=torch.cuda.get_device_name(),
        scope=__doc__,
        rounds=5,
        replays_per_round=20,
        cases=[],
        complete=False,
    )
    for context, batch, query_len in itertools.product((8192, 131072), (1, 16), (1, 4)):
        case = run_case(context, batch, query_len)
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        best = min(
            (c for c in case["candidates"] if c["bitwise_equal"]),
            key=lambda c: c["median_ms"],
        )
        print(
            json.dumps(
                dict(
                    context=context,
                    batch=batch,
                    query_len=query_len,
                    baseline_ms=case["baseline_ms"],
                    best=best,
                )
            ),
            flush=True,
        )
        torch.cuda.empty_cache()
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
