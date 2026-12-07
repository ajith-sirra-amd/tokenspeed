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

"""Compare fixed-capacity and visible-length partitioning of MSA decode scores."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path

MAX_BLOCKS = 8192
BLOCK_SIZE = 128
HEAD_DIM = 128


def launch(q, cache, scores, table, lengths, *, query_len: int, balanced: bool) -> None:
    from tokenspeed_kernel._triton import triton
    from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
        _decode_block_score_kernel,
    )

    _decode_block_score_kernel[(lengths.numel(), 64)](
        q,
        cache,
        scores,
        table,
        lengths,
        num_index_heads=q.shape[1],
        scale=HEAD_DIM**-0.5,
        init_blocks=1,
        local_blocks=2,
        decode_query_len=query_len,
        max_blocks=MAX_BLOCKS,
        num_chunks=64,
        partition_by_visible_blocks=balanced,
        stride_q_n=q.stride(0),
        stride_q_h=q.stride(1),
        stride_q_d=q.stride(2),
        stride_k_page=cache.stride(0),
        stride_k_pos=cache.stride(1),
        stride_k_d=cache.stride(2),
        stride_s_n=scores.stride(0),
        stride_s_h=scores.stride(1),
        stride_s_b=scores.stride(2),
        stride_bt_b=table.stride(0),
        head_dim=HEAD_DIM,
        BLOCK_Q=triton.next_power_of_2(query_len),
        BLOCK_K=BLOCK_SIZE,
        num_warps=4,
        num_stages=2,
    )


def run_case(
    *, batch: int, context: int, query_len: int, heads: int, mode: str
) -> dict:
    import torch

    torch.manual_seed(31)
    torch.backends.cuda.matmul.allow_tf32 = False
    pages_per_request = math.ceil(context / BLOCK_SIZE)
    pages = batch * pages_per_request
    keys = torch.randn(pages, BLOCK_SIZE, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    table = torch.full((batch, MAX_BLOCKS), -1, dtype=torch.int32, device="cuda")
    table[:, :pages_per_request].copy_(
        torch.randperm(pages, dtype=torch.int32, device="cuda").view(
            batch, pages_per_request
        )
    )
    q = torch.randn(
        batch * query_len, heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda"
    )
    lengths = torch.full((batch,), context, dtype=torch.int32, device="cuda")
    outputs = [
        torch.full(
            (batch * query_len, heads, MAX_BLOCKS),
            -float("inf"),
            dtype=torch.float32,
            device="cuda",
        )
        for _ in range(2)
    ]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs = []
    for balanced, output, stream in zip((False, True), outputs, streams):
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            launch(
                q, keys, output, table, lengths, query_len=query_len, balanced=balanced
            )
            with torch.cuda.graph(graph, stream=stream):
                launch(
                    q,
                    keys,
                    output,
                    table,
                    lengths,
                    query_len=query_len,
                    balanced=balanced,
                )
        stream.synchronize()
        graphs.append(graph)
    checked_lengths = []
    # Exercise empty/padded requests, ragged lengths, shrinking and regrowth
    # without recapturing graphs or changing buffer addresses.
    for fraction in (1.0, 0.37, 0.83):
        values = [
            max(query_len, int(context * fraction) - i * 17) for i in range(batch)
        ]
        if batch > 1:
            values[-1] = 0 if fraction == 0.37 else query_len + 1
        lengths.copy_(torch.tensor(values, dtype=torch.int32, device="cuda"))
        q.normal_()
        for output, graph in zip(outputs, graphs):
            output.fill_(-float("inf"))
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
        if not torch.isfinite(outputs[0]).any():
            raise AssertionError("No finite block scores were validated")
        if context == 4097:
            # An independent FP32 reference supplements equality to the old
            # partition, covering causality, forced blocks and untouched tails.
            expected = torch.full_like(outputs[0], -float("inf"))
            for request, length in enumerate(values):
                if length == 0:
                    continue
                block_count = math.ceil(length / BLOCK_SIZE)
                selected_keys = (
                    keys[table[request, :block_count].long()].flatten(0, 1).float()
                )
                for query_index in range(query_len):
                    row = request * query_len + query_index
                    visible = length - query_len + query_index + 1
                    logits = q[row].float() @ selected_keys.T * HEAD_DIM**-0.5
                    logits[:, visible:] = -float("inf")
                    scores = logits.view(heads, block_count, BLOCK_SIZE).amax(-1)
                    visible_blocks = math.ceil(visible / BLOCK_SIZE)
                    scores[:, :1] = float("inf")
                    scores[:, max(0, visible_blocks - 2) : visible_blocks] = float(
                        "inf"
                    )
                    expected[row, :, :block_count] = scores
            torch.testing.assert_close(outputs[1], expected, atol=1e-5, rtol=1e-5)
        checked_lengths.append(values)
    result = {
        "batch": batch,
        "context": context,
        "query_len": query_len,
        "index_heads": heads,
        "checked_lengths": checked_lengths,
        "passed": True,
    }
    if mode == "tune":
        lengths.fill_(context)
        rotation = math.ceil(512 * 1024**2 / (keys.numel() * keys.element_size()))
        cache_set = [keys] + [keys.clone() for _ in range(rotation - 1)]
        graphs = []
        for balanced, output, stream in zip((False, True), outputs, streams):
            output.fill_(-float("inf"))
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                for cache in cache_set:
                    launch(
                        q,
                        cache,
                        output,
                        table,
                        lengths,
                        query_len=query_len,
                        balanced=balanced,
                    )
            stream.synchronize()
            graphs.append(graph)
        for graph in graphs:
            for _ in range(3):
                graph.replay()
        torch.cuda.synchronize()
        samples = [[], []]
        for round_index in range(6):
            for index in ((0, 1) if round_index % 2 == 0 else (1, 0)):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                for _ in range(10):
                    graphs[index].replay()
                end.record()
                end.synchronize()
                samples[index].append(start.elapsed_time(end) * 1000 / (10 * rotation))
        result.update(
            rotation_bytes=rotation * keys.numel() * keys.element_size(),
            baseline_samples_us=samples[0],
            balanced_samples_us=samples[1],
            baseline_median_us=statistics.median(samples[0]),
            balanced_median_us=statistics.median(samples[1]),
        )
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("check", "tune"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    device = torch.cuda.get_device_properties(0)
    if not device.gcnArchName.startswith("gfx950"):
        raise RuntimeError("This experiment requires AMD gfx950")
    report = {
        "mode": args.mode,
        "device": device.name,
        "source_sha": os.environ["GITHUB_SHA"],
        "max_blocks": MAX_BLOCKS,
        "scope": "Isolated MSA score partition comparison; not an end-to-end benchmark",
        "results": [],
        "passed": False,
    }
    for batch in (1, 8, 64):
        for context in (8192, 131072, 524288, 1000000):
            report["results"].append(
                run_case(
                    batch=batch, context=context, query_len=4, heads=1, mode=args.mode
                )
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.mode == "check":
        for query_len, heads in ((1, 1), (1, 4), (4, 4)):
            report["results"].append(
                run_case(
                    batch=3,
                    context=4097,
                    query_len=query_len,
                    heads=heads,
                    mode=args.mode,
                )
            )
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
