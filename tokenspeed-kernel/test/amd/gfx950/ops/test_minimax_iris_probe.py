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

"""Compare row windows and staged reductions at MiniMax's hidden width.

This is a multi-GPU operator diagnostic, not a serving benchmark. Runtime
selection remains unchanged. All timed paths round the peer sum to BF16.
"""

from __future__ import annotations

import json
import math
import os
import random
import socket
import statistics
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    iris_pull_oneshot_rmsnorm,
    iris_pull_oneshot_rmsnorm_persistent,
)
from tokenspeed_kernel.ops.communication.iris import create_iris_ar_rmsnorm_state
from utils import is_cdna4

pytestmark = pytest.mark.skipif(not is_cdna4(), reason="gfx950 Iris probe")
ROWS = (64, 128, 129, 256, 257, 512, 1024, 2048, 4096, 8192, 16384, 32768)
WIDTH, EPS, REPEATS = 6144, 1e-5, 32
MODES = ("row_owned", "staged_bf16", "staged_persistent_bf16")


def contribution(base, rank, step):
    result = (base + (rank + 1) * (step + 1) / 8).bfloat16()
    result[:, 0] = -0.0
    return result


def reference(base, residual, weight, world, step, *, round_peer_sum):
    summed = torch.zeros_like(base, dtype=torch.float32)
    for peer in range(world):
        summed += contribution(base, peer, step).float()
    if round_peer_sum:
        summed = summed.bfloat16().float()
    added = summed + residual.float()
    norm = added * torch.rsqrt(added.square().mean(-1, keepdim=True) + EPS)
    return (norm * weight.float()).bfloat16(), added.bfloat16()


def bf16_distance(left, right):
    def ordered(value):
        bits = value.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(left) - ordered(right)).abs().max().item()


def worker(rank, world, port, output):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://localhost:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=120),
    )
    try:
        state = create_iris_ar_rmsnorm_state(
            group=dist.group.WORLD,
            rank_in_group=rank,
            max_token_num=max(ROWS),
            hidden_dim=WIDTH,
            dtype=torch.bfloat16,
            device=device,
            persistent=False,
        )
        assert state._row_owned is not None and state._row_owned.max_rows == 128
        # Use the same symmetric-heap primitive as the existing staged path.
        # The public state selected row ownership, so it did not allocate this.
        staged = state._ctx.zeros((max(ROWS), WIDTH), dtype=torch.bfloat16)
        heap_bases = state._ctx.get_heap_bases()
        torch.cuda.synchronize()
        dist.barrier()
        reports = []
        for rows in ROWS:
            torch.manual_seed(813 + rows)
            base = torch.randn(rows, WIDTH, device=device)
            residual = torch.randn(rows, WIDTH, device=device).bfloat16()
            weight = torch.linspace(0.5, 1.5, WIDTH, device=device).bfloat16()
            partial = contribution(base, rank, 0)
            destinations = {
                mode: (torch.empty_like(partial), torch.empty_like(partial))
                for mode in (*MODES, "staged_fp32", "staged_persistent_fp32")
            }

            def run(mode):
                norm, res = destinations[mode]
                if mode == "row_owned":
                    state.fused(
                        partial, residual, weight, EPS, norm_out=norm, residual_out=res
                    )
                else:
                    view = staged[:rows]
                    view.copy_(partial)
                    state._ctx.device_barrier()
                    if mode in ("staged_persistent_bf16", "staged_persistent_fp32"):
                        kernel = iris_pull_oneshot_rmsnorm_persistent
                        grid = (
                            min(
                                rows,
                                torch.cuda.get_device_properties(
                                    rank
                                ).multi_processor_count,
                            ),
                        )
                    else:
                        kernel = iris_pull_oneshot_rmsnorm
                        grid = (rows,)
                    kernel[grid](
                        view,
                        residual,
                        weight,
                        norm,
                        res,
                        rows,
                        heap_bases,
                        iris_rank=rank,
                        world_size=world,
                        rank_start=0,
                        rank_stride=1,
                        HIDDEN_SIZE=WIDTH,
                        BLOCK_SIZE=triton.next_power_of_2(WIDTH),
                        EPS=EPS,
                        ROUND_REDUCTION_TO_INPUT_DTYPE=not mode.endswith("_fp32"),
                        PEER_LOAD_HINT=math.gcd(WIDTH * 2, 16),
                        num_warps=8,
                    )
                    state._ctx.device_barrier()

            max_ulp = {mode: 0 for mode in destinations}

            def check(mode, step):
                expected_norm, expected_res = reference(
                    base,
                    residual,
                    weight,
                    world,
                    step,
                    round_peer_sum=not mode.endswith("_fp32"),
                )
                norm, res = destinations[mode]
                assert torch.isfinite(norm).all() and torch.isfinite(res).all()
                torch.testing.assert_close(res, expected_res, rtol=0, atol=0)
                difference = bf16_distance(norm, expected_norm)
                assert difference <= 1, (rank, rows, mode, difference)
                max_ulp[mode] = max(max_ulp[mode], difference)

            for mode in destinations:
                run(mode)
                check(mode, 0)
            rounding_changes = torch.count_nonzero(
                destinations["staged_bf16"][1] != destinations["staged_fp32"][1]
            ).item()
            assert rounding_changes > 0
            graphs = {}
            for mode in MODES:
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run(mode)
                graphs[mode] = graph
            for step in range(1, 4):
                partial.copy_(contribution(base, rank, step))
                for mode in MODES:
                    # Verify that a late participant still makes progress.
                    if rank == step % world:
                        torch.cuda._sleep(20000)
                    graphs[mode].replay()
                    check(mode, step)
            timed = {}
            for mode in MODES:
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(REPEATS):
                        run(mode)
                timed[mode] = graph
                graph.replay()
            torch.cuda.synchronize()
            samples = {mode: [] for mode in MODES}
            rng = random.Random(512)
            for _ in range(6):
                order = list(MODES)
                rng.shuffle(order)
                for mode in order:
                    dist.barrier()
                    begin, end = (
                        torch.cuda.Event(enable_timing=True) for _ in range(2)
                    )
                    begin.record()
                    timed[mode].replay()
                    end.record()
                    end.synchronize()
                    samples[mode].append(begin.elapsed_time(end) * 1000 / REPEATS)
            for mode in MODES:
                check(mode, 3)
            reports.append(
                {
                    "rows": rows,
                    "width": WIDTH,
                    "passed": True,
                    "graph_replays": 3,
                    "rank_skew_checked": True,
                    "reference_max_ulp": max_ulp,
                    "fp32_vs_bf16_changed_residual_elements": rounding_changes,
                    "row_owned_launches": math.ceil(rows / 128),
                    "timing": {
                        "repeats": REPEATS,
                        "samples_us": samples,
                        "median_us": {
                            mode: statistics.median(v) for mode, v in samples.items()
                        },
                    },
                }
            )
            torch.cuda.synchronize()
            dist.barrier()
        path = Path(output) / f"iris-probe-tp{world}-rank{rank}.json"
        path.write_text(
            json.dumps(
                {
                    "rank": rank,
                    "tp": world,
                    "source_sha": os.environ.get("GITHUB_SHA", "local-unrecorded"),
                    "device": torch.cuda.get_device_name(rank),
                    "passed": True,
                    "scope": "Warm-input isolated communication diagnostic; all ranks timed separately, including copy and barriers for staged mode. Not serving throughput.",
                    "cases": reports,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp", [4, 8])
def test_minimax_iris_paths(tp, tmp_path):
    if torch.cuda.device_count() < tp:
        pytest.skip(f"The collective test requires {tp} GPUs")
    # A missing dependency fails this experiment rather than silently skipping it.
    output = Path(os.environ.get("MINIMAX_IRIS_REPORT_DIR", str(tmp_path)))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    context = mp.spawn(worker, args=(tp, port, str(output)), nprocs=tp, join=False)
    deadline = time.monotonic() + 900
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Iris probe did not finish before the process deadline"
                )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=10)
    for rank in range(tp):
        report = json.loads((output / f"iris-probe-tp{tp}-rank{rank}.json").read_text())
        assert report["passed"] and len(report["cases"]) == len(ROWS)
