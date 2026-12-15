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

"""Isolated NVFP4 prefill scorer comparison; no serving selection changes."""

import argparse
import json
import math
import statistics
from pathlib import Path
from test.ci_system.minimax_amd_gluon_index_probe import capture

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _prefill_block_score_kernel,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.prefill_indexer import (
    launch_gluon_msa_nvfp4_prefill_scores_gfx950,
)


def run_case(context, width, batch):
    dim, heads = 128, 1
    pages = (context + width + 127) // 128
    torch.manual_seed(83)
    values = torch.randn(batch * pages, 128, dim, device="cuda", dtype=torch.bfloat16)
    data, scales = torch_quantize_fp4_kv(values)
    base = torch.cat((data, scales), -1).contiguous()
    del values, data, scales
    rotations = math.ceil(512 * 1024**2 / base.numel())
    caches = [base.clone() for _ in range(rotations)]
    query = torch.randn(batch * width, heads, dim, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    starts = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * width
    prefix = torch.full((batch,), context, device="cuda", dtype=torch.int32)
    lens = prefix + width
    cu_count = torch.cuda.get_device_properties(0).multi_processor_count

    def auto_chunks(bq):
        return min(
            16,
            triton.next_power_of_2(
                triton.cdiv(cu_count, triton.cdiv(batch * width, bq) * heads)
            ),
        )

    configs = [
        ("portable", 64, auto_chunks(64)),
        ("gluon", 32, auto_chunks(32)),
        ("gluon", 64, auto_chunks(64)),
        ("gluon", 64, 16),
    ]
    configs = list(dict.fromkeys(configs))
    scores = {
        c: torch.full((batch * width, heads, pages), -torch.inf, device="cuda")
        for c in configs
    }

    def launch(c, cache):
        backend, bq, chunks = c
        if backend == "portable":
            _prefill_block_score_kernel[
                (triton.cdiv(width, bq), batch * heads, chunks)
            ](
                query,
                cache,
                scores[c],
                table,
                starts,
                lens,
                prefix,
                heads,
                dim**-0.5,
                init_blocks=0,
                local_blocks=1,
                stride_q_n=query.stride(0),
                stride_q_h=query.stride(1),
                stride_q_d=query.stride(2),
                stride_k_page=cache.stride(0),
                stride_k_pos=cache.stride(1),
                stride_k_d=cache.stride(2),
                stride_s_n=scores[c].stride(0),
                stride_s_h=scores[c].stride(1),
                stride_s_b=scores[c].stride(2),
                stride_bt_b=table.stride(0),
                head_dim=dim,
                FP4=True,
                num_chunks=chunks,
                BLOCK_Q=bq,
                BLOCK_K=128,
                num_warps=8,
                num_stages=2,
            )
        else:
            launch_gluon_msa_nvfp4_prefill_scores_gfx950(
                query,
                cache,
                scores[c],
                table,
                starts,
                lens,
                prefix,
                max_query_len=width,
                scale=dim**-0.5,
                init_blocks=0,
                local_blocks=1,
                block_q=bq,
                chunks=chunks,
            )

    for c in configs:
        launch(c, base)
    for c in configs[1:]:
        torch.testing.assert_close(scores[c], scores[configs[0]], rtol=2e-5, atol=2e-5)
    graphs = {}
    for c in configs:

        def wave(c=c):
            for cache in caches:
                launch(c, cache)

        graphs[c] = capture(wave)
    samples = {c: [] for c in configs}
    for n in range(5):
        for c in configs if n % 2 == 0 else configs[::-1]:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            begin.record()
            graphs[c].replay()
            end.record()
            end.synchronize()
            samples[c].append(begin.elapsed_time(end) / rotations)
    baseline = statistics.median(samples[configs[0]])
    return dict(
        context=context,
        query_length=width,
        batch=batch,
        heads=heads,
        dim=dim,
        cache_rotation_bytes=rotations * base.numel(),
        candidates=[
            dict(
                backend=c[0],
                query_tile=c[1],
                chunks=c[2],
                samples_ms=samples[c],
                median_ms=statistics.median(samples[c]),
                reduction_percent=100 * (1 - statistics.median(samples[c]) / baseline),
            )
            for c in configs
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for case in [
        (8192, 1024, 1),
        (131072, 64, 1),
        (131072, 1024, 1),
        (131072, 4096, 1),
        (131072, 256, 16),
    ]:
        result = run_case(*case)
        results.append(result)
        args.output.write_text(
            json.dumps(
                dict(
                    scope="Isolated kernel timings, five alternating graph rounds over >=512MiB rotating caches; not serving throughput",
                    cases=results,
                ),
                indent=2,
            )
            + "\n"
        )
        print(json.dumps(result), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
