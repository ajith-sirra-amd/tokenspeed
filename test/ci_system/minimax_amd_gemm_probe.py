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

"""Explore native UE8M0 MXFP8 decode tiles without changing runtime dispatch."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path


def projection_shapes(tp: int) -> dict[str, tuple[int, int]]:
    """Return (N, K) for the four repeated MiniMax-M3.1-Flash projections.

    The checkpoint has hidden=6144, 64 query heads of width 128, four KV
    and index-query heads, index width 128, and shared FFN width 3072.
    QKV and index replication follows MinimaxM3QKVParallelLinearWithIndexer.
    """
    if tp not in (4, 8):
        raise ValueError("This checkpoint experiment covers TP4 and TP8")
    q = 64 * 128 // tp
    kv = max(1, 4 // tp) * 128
    return {
        "qkv_index": (q + 3 * kv + 128, 6144),
        "attention_output": (6144, q),
        "shared_gate_up": (2 * 3072 // tp, 6144),
        "shared_down": (6144, 3072 // tp),
    }


def candidate_configs(
    m: int, k: int, baseline: tuple[int, ...]
) -> list[tuple[int, ...]]:
    """Small sweep of existing tile families; preserve the kernel's K constraints."""
    tiles = (
        [
            (16, 32, 128, 1, 2, 3),
            (32, 32, 128, 1, 2, 4),
            (16, 64, 256, 1, 4, 3),
            (32, 64, 256, 2, 4, 3),
        ]
        if m <= 32
        else [
            (64, 64, 128, 1, 2, 3),
            (64, 32, 256, 2, 2, 3),
            (32, 64, 256, 2, 4, 3),
            (64, 64, 128, 2, 4, 2),
        ]
    )
    configs = [baseline]
    for bm, bn, bk, wm, wn, buffers in tiles:
        for split in (1, 2, 4):
            k_tiles = math.ceil(k / bk)
            if k_tiles % split or k_tiles // split < 2:
                continue
            config = (bm, bn, bk, wm, wn, min(buffers, k_tiles // split), split, 8)
            if config not in configs:
                configs.append(config)
    return configs


def run_case(
    m: int, n: int, k: int, *, mode: str, rotation_mib: int, rounds: int
) -> dict:
    import torch
    from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
        _choose_config,
        _launch,
    )

    torch.manual_seed(23)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = (torch.randn((m, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sa = torch.randint(120, 130, (m, k // 32), device="cuda", dtype=torch.uint8)
    sb = torch.randint(118, 128, (n, k // 32), device="cuda", dtype=torch.uint8)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def reference():
        return torch_mm_fp8_blockscale(a, b, sa, sb, torch.float32, block_size=[1, 32])

    baseline = _choose_config(m, n, k, False)
    configs = candidate_configs(m, k, baseline)
    weight_bytes = b.numel() * b.element_size() + sb.numel() * sb.element_size()
    rotation = math.ceil(rotation_mib * 1024**2 / weight_bytes) if mode == "tune" else 1
    weights = [(b, sb)] + [(b.clone(), sb.clone()) for _ in range(rotation - 1)]
    stream = torch.cuda.Stream()
    records = []
    for config in configs:
        bm, bn, _, _, _, _, split, _ = config
        counters = torch.zeros(
            math.ceil(m / bm) * math.ceil(n / bn) if split > 1 else 0,
            device="cuda",
            dtype=torch.int32,
        )
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _launch(a, b, sa, sb, out, config, counters)
            with torch.cuda.graph(graph, stream=stream):
                for weight, scale in weights:
                    _launch(a, weight, sa, scale, out, config, counters)
        stream.synchronize()
        # Mutating the activations also catches stale graph output. Reuse all
        # counters without resetting them, as the serving graphs do.
        torch.manual_seed(24)
        for _ in range(3):
            a.copy_((torch.randn((m, k), device="cuda") * 0.5).to(a.dtype))
            sa.random_(120, 130)
            expected = reference()
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=2**-8)
            if torch.count_nonzero(counters).item():
                raise AssertionError("Split-K counters were not reset by the kernel")
        record = {"config": config, "passed": True, "baseline": config == baseline}
        if mode == "tune":
            for _ in range(5):
                graph.replay()
            torch.cuda.synchronize()
            # Each graph traverses >rotation_mib of distinct weight addresses.
            # Time only device execution, retaining every sample for review.
            samples = []
            for _ in range(rounds):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                start.record()
                for _ in range(20):
                    graph.replay()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) * 1000 / (20 * rotation))
            record.update(median_us=statistics.median(samples), samples_us=samples)
        print(json.dumps({"shape": [m, n, k], **record}), flush=True)
        records.append(record)
        del graph
    return {
        "shape": [m, n, k],
        "weight_rotation_bytes": rotation * weight_bytes,
        "rotations": rotation,
        "candidates": records,
        "passed": True,
    }


def validate_report(report, *, source_sha, tp, rows):
    """Require exact shape coverage, correctness and reproducible timings."""
    if not (
        report["passed"] is True
        and report["source_sha"] == source_sha
        and report["tp"] == tp
        and report["rows"] == list(rows)
        and report["mode"] == "tune"
        and "MI355" in report["device"]
    ):
        raise ValueError("GEMM probe identity or mode mismatch")
    expected = {
        (name, m, n, k) for name, (n, k) in projection_shapes(tp).items() for m in rows
    }
    seen = set()
    for case in report["results"]:
        identity = (case["projection"], *case["shape"])
        if identity in seen or identity not in expected or case["passed"] is not True:
            raise ValueError("Missing, repeated or failed GEMM shape")
        seen.add(identity)
        m, n, k = case["shape"]
        weight_bytes = n * k + n * (k // 32)
        if not (
            case["rotations"] > 0
            and case["weight_rotation_bytes"] == case["rotations"] * weight_bytes
            and case["weight_rotation_bytes"] >= 512 * 1024**2
        ):
            raise ValueError("Insufficient or inconsistent weight rotation")
        candidates = case["candidates"]
        baselines = [c for c in candidates if c["baseline"] is True]
        if len(baselines) != 1:
            raise ValueError("Expected one baseline per shape")
        expected_configs = candidate_configs(m, k, tuple(baselines[0]["config"]))
        if [tuple(c["config"]) for c in candidates] != expected_configs:
            raise ValueError("Candidate coverage is incomplete")
        for candidate in candidates:
            samples = candidate["samples_us"]
            if not (
                candidate["passed"] is True
                and len(samples) >= 5
                and all(math.isfinite(s) and s > 0 for s in samples)
                and math.isclose(
                    candidate["median_us"], statistics.median(samples), rel_tol=1e-12
                )
            ):
                raise ValueError("Incorrect candidate or invalid timing evidence")
    if seen != expected:
        raise ValueError("GEMM shape coverage is incomplete")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, choices=(4, 8), required=True)
    parser.add_argument("--mode", choices=("check", "tune"), required=True)
    parser.add_argument(
        "--rows", type=int, nargs="+", choices=(16, 32, 64, 128, 256), required=True
    )
    parser.add_argument("--rotation-mib", type=int, required=True)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.rows) != len(set(args.rows)):
        parser.error("Each row count must be unique")
    if args.rotation_mib < 512 or args.rounds < 5:
        parser.error("Use at least 512 MiB of rotating weights and five timing rounds")
    import torch

    properties = torch.cuda.get_device_properties(0)
    if not properties.gcnArchName.startswith("gfx950"):
        raise RuntimeError("This experiment requires gfx950")
    report = {
        "mode": args.mode,
        "tp": args.tp,
        "rows": args.rows,
        "source_sha": os.environ["GITHUB_SHA"],
        "device": properties.name,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "scope": "Isolated true-MXFP8 GEMM exploration; no serving dispatch changes",
        "results": [],
        "passed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, (n, k) in projection_shapes(args.tp).items():
        for m in args.rows:
            result = run_case(
                m,
                n,
                k,
                mode=args.mode,
                rotation_mib=args.rotation_mib,
                rounds=args.rounds,
            )
            report["results"].append({"projection": name, **result})
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    report["passed"] = True
    if args.mode == "tune":
        validate_report(
            report, source_sha=os.environ["GITHUB_SHA"], tp=args.tp, rows=args.rows
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
