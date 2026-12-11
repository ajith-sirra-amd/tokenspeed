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

"""Measure MiniMax BF16 versus NVFP4 index storage with identical decoded keys."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path


def compare_samples(bf16_ms: list[float], nvfp4_ms: list[float]) -> dict:
    """Compare alternating graph timings; positive change means slower FP4."""
    if len(bf16_ms) != len(nvfp4_ms) or len(bf16_ms) < 3:
        raise ValueError("Require at least three matched timing rounds")
    if any(not math.isfinite(x) or x <= 0 for x in bf16_ms + nvfp4_ms):
        raise ValueError("GPU timings must be positive and finite")
    baseline = statistics.median(bf16_ms)
    candidate = statistics.median(nvfp4_ms)
    return {
        "bf16_ms": bf16_ms,
        "nvfp4_ms": nvfp4_ms,
        "bf16_median_ms": baseline,
        "nvfp4_median_ms": candidate,
        "latency_change_percent": 100 * (candidate / baseline - 1),
    }


def run_case(context: int, batch: int, query_len: int, mode: str) -> dict:
    import torch
    from tokenspeed_kernel.numerics.torch.kvcache import (
        torch_dequantize_fp4_kv,
        torch_quantize_fp4_kv,
    )
    from tokenspeed_kernel.ops.attention.msa._triton.indexer import minimax_indexer

    # MiniMax has four index-query heads, hence one local head at TP4.
    torch.manual_seed(91)
    dim, heads, pages = 128, 1, context // 128
    rows = batch * context
    source = torch.randn(rows, dim, device="cuda", dtype=torch.bfloat16)
    payload, scales = torch_quantize_fp4_kv(source)
    dense = torch_dequantize_fp4_kv(payload, scales)
    packed = torch.cat((payload, scales), dim=-1)
    table = torch.arange(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    seq = torch.full((batch,), context, device="cuda", dtype=torch.int32)
    slots = (
        torch.arange(batch, device="cuda")[:, None] * context
        + torch.arange(context - query_len, context, device="cuda")[None, :]
    ).flatten()
    query = torch.randn(
        batch * query_len, heads, dim, device="cuda", dtype=torch.bfloat16
    )
    original_tail = source[slots].contiguous()
    decoded_tail = dense[slots].contiguous()
    del source, payload, scales
    caches = {"bf16": dense, "nvfp4": packed}
    tails = {"bf16": decoded_tail, "nvfp4": original_tail}
    options = dict(
        topk=16,
        scale=dim**-0.5,
        init_blocks=0,
        local_blocks=1,
        max_blocks=pages,
        enable_pdl=False,
    )
    if mode == "decode":
        options["decode_query_len"] = query_len
    else:
        options.update(
            cu_seqlens_q=torch.arange(batch + 1, device="cuda", dtype=torch.int32)
            * query_len,
            prefix_lens=seq - query_len,
            max_query_len=query_len,
        )

    def call(dtype):
        return minimax_indexer(
            query, tails[dtype], caches[dtype], slots, table, seq, **options
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs, outputs = {}, {}
    with torch.cuda.stream(stream):
        for dtype in caches:
            for _ in range(3):
                call(dtype)
    torch.cuda.current_stream().wait_stream(stream)
    for dtype in caches:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[dtype] = call(dtype)
        graphs[dtype] = graph
        graph.replay()
    torch.cuda.synchronize()
    # Same decoded values isolate storage/unpacking from index-selection changes.
    torch.testing.assert_close(
        outputs["bf16"].sort(-1).values,
        outputs["nvfp4"].sort(-1).values,
        rtol=0,
        atol=0,
    )
    timings = {dtype: [] for dtype in caches}
    for round_index in range(5):
        order = ("bf16", "nvfp4") if round_index % 2 == 0 else ("nvfp4", "bf16")
        for dtype in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                graphs[dtype].replay()
            end.record()
            end.synchronize()
            timings[dtype].append(start.elapsed_time(end) / 20)
    return dict(
        context=context,
        batch=batch,
        query_len=query_len,
        mode=mode,
        local_index_heads=heads,
        selected_blocks_equal=True,
        **compare_samples(timings["bf16"], timings["nvfp4"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("This experiment requires an AMD GPU")
    report = {
        "source_sha": os.environ["GITHUB_SHA"],
        "gpu": torch.cuda.get_device_name(0),
        "scope": "Isolated full index operation (store, score, Top-K), graph replay. Warm-cache timings; no serving-throughput claim. BF16 stores the same quantized values as NVFP4.",
        "rounds": 5,
        "replays_per_round": 20,
        "cases": [],
        "complete": False,
    }
    for context in (8192, 131072):
        for batch, query_len, mode in (
            (1, 4, "decode"),
            (16, 4, "decode"),
            (1, 2048, "prefill"),
            (16, 128, "prefill"),
        ):
            case = run_case(context, batch, query_len, mode)
            report["cases"].append(case)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(case), flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
