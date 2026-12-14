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

"""Compare direct vector reduction and matrix FP4 index scoring.

Only qualified candidates are timed; production dispatch is unchanged.
All scores must match to rtol=2e-5/atol=2e-5 and select identical Top-K blocks.
Timings cover warm-cache scoring, not serving or prefill.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
from pathlib import Path
from test.ci_system.minimax_amd_fp4_index_decode_tune import capture, measure

import torch
from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _decode_block_score_kernel,
)
from tokenspeed_kernel.ops.attention.msa._triton.vector_decode import (
    _vector_decode_block_score_kernel,
)


def launch(
    kind,
    query,
    cache,
    scores,
    table,
    seq,
    query_len,
    chunks,
    warps,
    block_q,
    init_blocks,
    local_blocks,
):
    if kind == "vector":
        _vector_decode_block_score_kernel[(seq.numel(), chunks)](
            query,
            cache,
            scores,
            table,
            seq,
            query_len,
            query.shape[-1] ** -0.5,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            cache.stride(0),
            cache.stride(1),
            scores.stride(0),
            scores.stride(1),
            scores.stride(2),
            table.stride(0),
            HEADS=query.shape[1],
            HEAD_DIM=query.shape[-1],
            BLOCK_Q=block_q,
            BLOCK_K=128,
            CHUNKS=chunks,
            INIT_BLOCKS=init_blocks,
            LOCAL_BLOCKS=local_blocks,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=False,
        )
    elif kind == "matrix":
        _decode_block_score_kernel[(seq.numel(), chunks)](
            query,
            cache,
            scores,
            table,
            seq,
            num_index_heads=query.shape[1],
            scale=query.shape[-1] ** -0.5,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            decode_query_len=query_len,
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
            head_dim=query.shape[-1],
            FP4=True,
            BLOCK_Q=block_q,
            BLOCK_K=128,
            num_warps=warps,
            num_stages=2,
        )
    else:
        raise ValueError(f"Unknown scorer: {kind}")


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    count = min(16, actual.shape[-1])
    torch.testing.assert_close(
        actual.topk(count, dim=-1).indices.sort(dim=-1).values,
        expected.topk(count, dim=-1).indices.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )
    finite = torch.isfinite(expected)
    return (
        float((actual[finite] - expected[finite]).abs().max().item())
        if finite.any()
        else 0.0
    )


def run_case(context, batch, query_len):
    torch.manual_seed(723)
    pages = context // 128
    values = torch.randn(batch * context, 128, device="cuda", dtype=torch.bfloat16)
    payload, scales = torch_quantize_fp4_kv(values)
    cache = torch.cat((payload, scales), -1).view(batch * pages, 128, 72)
    del values, payload, scales
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    seq = torch.full((batch,), context, device="cuda", dtype=torch.int32)
    query = torch.randn(batch * query_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    configs = [("matrix", 64, 4)] + [
        ("vector", c, w) for c, w in itertools.product((64, 256), (4, 8))
    ]
    scores = {
        c: torch.full((batch * query_len, 1, pages), -torch.inf, device="cuda")
        for c in configs
    }
    graphs = {
        c: capture(
            lambda c=c: launch(
                c[0],
                query,
                cache,
                scores[c],
                table,
                seq,
                query_len,
                c[1],
                c[2],
                query_len,
                0,
                1,
            )
        )
        for c in configs
    }
    errors = {c: 0.0 for c in configs}
    failed = {}
    for shortened in (False, True, False):
        seq.copy_(
            context
            - (torch.arange(batch, device="cuda", dtype=torch.int32) % 4 + 1) * 129
            if shortened
            else torch.full_like(seq, context)
        )
        for c in configs:
            scores[c].fill_(-torch.inf)
            graphs[c].replay()
        torch.cuda.synchronize()
        for c in configs:
            if c not in failed:
                try:
                    errors[c] = max(errors[c], compare(scores[c], scores[configs[0]]))
                except AssertionError as exc:
                    failed[c] = str(exc)
    if configs[0] in failed:
        raise ValueError("Baseline failed qualification")
    valid = [c for c in configs if c not in failed]
    samples = {c: [] for c in valid}
    for round_index in range(5):
        for c in (valid if round_index % 2 == 0 else list(reversed(valid))):
            samples[c].append(measure(graphs[c]))
    baseline = statistics.median(samples[configs[0]])
    rows = []
    for c in configs:
        row = dict(kind=c[0], chunks=c[1], warps=c[2], qualified=c not in failed)
        if c in failed:
            row["failure"] = failed[c]
        else:
            median = statistics.median(samples[c])
            row.update(
                samples_ms=samples[c],
                median_ms=median,
                max_abs_error=errors[c],
                latency_reduction_percent=100 * (1 - median / baseline),
            )
        rows.append(row)
    return dict(
        context=context,
        batch=batch,
        query_len=query_len,
        cache_bytes=cache.numel(),
        baseline_ms=baseline,
        candidates=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or "MI355" not in torch.cuda.get_device_name():
        raise RuntimeError("This timing experiment requires MI355X")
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
        print(json.dumps(case), flush=True)
        torch.cuda.empty_cache()
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
