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


"""Short MI350X communication microbenchmark, not end-to-end throughput."""

import json
import os
import statistics
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.iris import (
    create_iris_state,
    iris_all_reduce,
    iris_lamport_residual_rmsnorm,
    prepare_iris_lamport_residual_rmsnorm,
)
from tokenspeed_kernel.ops.layernorm import gemma_rmsnorm


def main():
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    reports = []
    state = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=128 * 6144,
        producer_direct_max_numel=128 * 6144,
        dtype=torch.bfloat16,
        heap_size=None,
        device=device,
    )
    for width in (4096, 6144):
        fused_state = prepare_iris_lamport_residual_rmsnorm(state, 128, width)
        for rows in (8, 32, 64, 128):
            torch.manual_seed(83)
            columns = torch.arange(rows * width, device=device).view(rows, width)
            original = ((columns % 7 - 3) * (rank + 1) / 8).bfloat16()
            residual = torch.randn(rows, width, device=device).bfloat16()
            weight = (torch.randn(width, device=device) / 16).bfloat16()
            cached_gain = weight + 1.0
            work = torch.empty_like(original)
            residual_work = torch.empty_like(residual)

            def execute(route):
                # Equal reset copies on every route prevent in-place norm
                # and RCCL mutation from accumulating across graph replays.
                work.copy_(original)
                residual_work.copy_(residual)
                if route == "rccl_then_norm":
                    dist.all_reduce(work)
                    return gemma_rmsnorm(work, weight, 1e-5, residual_work)
                if route == "iris_then_norm":
                    reduced = iris_all_reduce(state, work, safe=False)
                    return gemma_rmsnorm(reduced, weight, 1e-5, residual_work)
                if route == "iris_fused_cached_gain":
                    return iris_lamport_residual_rmsnorm(
                        fused_state,
                        work,
                        residual_work,
                        cached_gain,
                        1e-5,
                        weight_offset=0.0,
                    )
                if route == "iris_fused_norm":
                    return iris_lamport_residual_rmsnorm(
                        fused_state,
                        work,
                        residual_work,
                        weight,
                        1e-5,
                        weight_offset=1.0,
                    )
                raise ValueError(route)

            expected = execute("rccl_then_norm")
            expected = tuple(value.clone() for value in expected)
            graphs = {}
            for route in (
                "rccl_then_norm",
                "iris_then_norm",
                "iris_fused_cached_gain",
                "iris_fused_norm",
            ):
                for _ in range(3):
                    output = execute(route)
                torch.cuda.synchronize()
                # Exact partial sums above make this a norm-only comparison.
                torch.testing.assert_close(output[0], expected[0], rtol=8e-3, atol=1e-4)
                torch.testing.assert_close(output[1], expected[1], rtol=0, atol=0)
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                # Amortize Python graph submission: one replay contains 20
                # collectives, each with the same reset copies on every route.
                with torch.cuda.graph(graph):
                    for _ in range(20):
                        output = execute(route)
                graphs[route] = graph
            timings = {route: [] for route in graphs}
            for repeat in range(6):
                routes = list(graphs)
                if repeat % 2:
                    routes.reverse()
                for route in routes:
                    graph = graphs[route]
                    for _ in range(5):
                        graph.replay()
                    torch.cuda.synchronize()
                    dist.barrier()
                    start, end = (
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    )
                    start.record()
                    for _ in range(100):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    microseconds = start.elapsed_time(end) * 1000 / (100 * 20)
                    slowest = torch.tensor(
                        microseconds, device=device, dtype=torch.float64
                    )
                    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                    timings[route].append(slowest.item())
            summary = {
                route: statistics.median(times) for route, times in timings.items()
            }
            report = {
                "tp": world,
                "rows": rows,
                "width": width,
                "median_slowest_rank_us_including_reset": summary,
                "samples_us": timings,
                "cached_fused_to_fp32_gain_speedup": summary["iris_fused_cached_gain"]
                / summary["iris_fused_norm"],
                "rccl_to_fused_speedup": summary["rccl_then_norm"]
                / summary["iris_fused_norm"],
                "iris_to_fused_speedup": summary["iris_then_norm"]
                / summary["iris_fused_norm"],
            }
            reports.append(report)
            if rank == 0:
                print(json.dumps(report), flush=True)
            if rows == 64 and width == 6144:
                for route in graphs:
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as profile:
                        execute(route)
                        torch.cuda.synchronize()
                    if rank == 0:
                        profile.export_chrome_trace(
                            f"/results/tp{world}-{route}-trace.json"
                        )
    if rank == 0:
        Path(f"/results/tp{world}-communication.json").write_text(
            json.dumps(
                {
                    "source": os.environ["PR_SOURCE"],
                    "gpu": torch.cuda.get_device_name(),
                    "tp": world,
                    "reset_copies_included": True,
                    "operations_per_graph": 20,
                    "end_to_end": False,
                    "results": reports,
                },
                indent=2,
            )
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
