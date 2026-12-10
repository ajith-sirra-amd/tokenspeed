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

"""Check and time split sparse-prefill attention without selecting it in serving."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path


def case_specs():
    return [
        ("causal-boundaries", (129, 0, 3), (0, 77, 127)),
        ("ragged-prefix", (7, 129), (2305, 517)),
        ("8k-short", (128,), (8192 - 128,)),
        ("8k-chunk", (1024,), (5734,)),
        ("8k-ragged-chunk", (410, 614), (7782, 5734)),
        ("64k-chunk", (1024,), (65536,)),
    ]


def make_case(lengths, prefixes, *, fp8: bool, seed: int):
    import torch

    torch.manual_seed(seed)
    blocks = [math.ceil((p + n) / 128) for p, n in zip(prefixes, lengths)]
    table = torch.zeros((len(lengths), max(blocks)), dtype=torch.int32)
    pages = torch.randperm(sum(blocks)) + 1
    cursor = 0
    for row, count in enumerate(blocks):
        table[row, :count] = pages[cursor : cursor + count]
        cursor += count
    q = torch.randn((sum(lengths), 16, 128), device="cuda", dtype=torch.bfloat16) * 0.5
    kv_shape = (1 + sum(blocks), 1, 128, 128)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    k = (torch.randn(kv_shape, device="cuda") * 0.5).to(dtype)
    v = (torch.randn(kv_shape, device="cuda") * 0.5).to(dtype)
    selected = torch.full((sum(lengths), 1, 16), -1, dtype=torch.int32)
    positions = []
    for request, (length, prefix) in enumerate(zip(lengths, prefixes)):
        for offset in range(length):
            position = prefix + offset
            visible = position // 128 + 1
            count = min(16, visible)
            choices = torch.randperm(visible)[:count]
            # Ensure a partially visible final page is tested as well.
            if not torch.any(choices == visible - 1):
                choices[-1] = visible - 1
            row = len(positions)
            selected[row, 0, :count] = choices
            if row % 7 == 0 and count > 1:
                selected[row, 0, 0] = -1
            positions.append((request, position))
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return {
        "q": q,
        "k": k,
        "v": v,
        "selected": selected.cuda(),
        "table": table.cuda(),
        "seq": torch.tensor(
            [p + n for p, n in zip(prefixes, lengths)], device="cuda", dtype=torch.int32
        ),
        "cu": torch.tensor(cu, device="cuda", dtype=torch.int32),
        "prefix": torch.tensor(prefixes, device="cuda", dtype=torch.int32),
        "max_query_len": max(lengths),
        "positions": positions,
        "k_descale": 0.75 if fp8 else 1.0,
        "v_descale": 1.25 if fp8 else 1.0,
    }


def baseline(case):
    import torch
    from tokenspeed_kernel.ops.attention.msa.triton import minimax_sparse_attention

    fp8 = case["k"].dtype == torch.float8_e4m3fn
    return minimax_sparse_attention(
        case["q"],
        case["k"],
        case["v"],
        case["selected"],
        case["table"],
        case["seq"],
        scale=128**-0.5,
        cu_seqlens_q=case["cu"],
        prefix_lens=case["prefix"],
        max_query_len=case["max_query_len"],
        k_scale=case["k_descale"] if fp8 else None,
        v_scale=case["v_descale"] if fp8 else None,
    )


def candidate(case, chunks):
    import torch
    from tokenspeed_kernel.ops.attention.msa._triton.prefill_split import (
        launch_split_prefill,
    )

    q = case["q"]
    out = torch.empty_like(q)
    partial = torch.empty((chunks, *q.shape), dtype=torch.float32, device=q.device)
    lse = torch.empty((chunks, *q.shape[:2]), dtype=torch.float32, device=q.device)

    def run():
        launch_split_prefill(
            q,
            case["k"],
            case["v"],
            case["selected"],
            case["table"],
            case["seq"],
            case["cu"],
            case["prefix"],
            out,
            partial,
            lse,
            max_query_len=case["max_query_len"],
            chunks=chunks,
            scale=128**-0.5,
            k_descale=case["k_descale"],
            v_descale=case["v_descale"],
        )
        return out

    return run


def reference(case, token):
    import torch

    request, position = case["positions"][token]
    selected = case["selected"][token, 0].cpu().tolist()
    blocks = [b for b in selected[: min(16, position // 128 + 1)] if b >= 0]
    if not blocks:
        return torch.zeros_like(case["q"][token], dtype=torch.float32)
    logical = torch.tensor(blocks, device="cuda")
    physical = case["table"][request, logical].long()
    positions = logical[:, None] * 128 + torch.arange(128, device="cuda")
    mask = positions.flatten() <= position
    k = (
        (case["k"].float()[physical] * case["k_descale"])
        .bfloat16()
        .float()
        .reshape(-1, 128)[mask]
    )
    v = (
        (case["v"].float()[physical] * case["v_descale"])
        .bfloat16()
        .float()
        .reshape(-1, 128)[mask]
    )
    logits = case["q"][token].float() @ k.T * 128**-0.5
    return torch.softmax(logits, dim=-1) @ v


def check_case(name, lengths, prefixes, *, fp8):
    import torch

    case = make_case(lengths, prefixes, fp8=fp8, seed=71)
    expected = baseline(case)
    tokens = sorted(
        set(
            [
                0,
                1,
                min(127, len(case["positions"]) - 1),
                len(case["positions"]) - 1,
                *range(0, len(case["positions"]), max(1, len(case["positions"]) // 8)),
            ]
        )
    )
    references = {t: reference(case, t) for t in tokens}
    for token, ref in references.items():
        torch.testing.assert_close(expected[token].float(), ref, atol=0.002, rtol=0.02)
    records = []
    for chunks in (1, 2, 4, 8):
        # Fresh inputs keep every partition choice on the same data.
        case = make_case(lengths, prefixes, fp8=fp8, seed=71)
        run = candidate(case, chunks)
        got = run()
        torch.testing.assert_close(got, expected, atol=0.002, rtol=0.02)
        maximum_error = (got.float() - expected.float()).abs().max().item()
        for token, ref in references.items():
            torch.testing.assert_close(got[token].float(), ref, atol=0.002, rtol=0.02)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        graph.replay()
        torch.testing.assert_close(got, expected, atol=0.002, rtol=0.02)
        for seed, query_scale in ((81, 1.0), (91, 4.0)):
            updated = make_case(lengths, prefixes, fp8=fp8, seed=seed)
            for key in ("q", "k", "v", "selected", "table"):
                case[key].copy_(updated[key])
            case["q"].mul_(query_scale)
            graph.replay()
            new_expected = baseline(case)
            torch.testing.assert_close(got, new_expected, atol=0.002, rtol=0.02)
            for token in tokens:
                torch.testing.assert_close(
                    got[token].float(), reference(case, token), atol=0.002, rtol=0.02
                )
        # Fully empty selected rows must contribute zero, including merge.
        case["selected"].fill_(-1)
        graph.replay()
        assert torch.isfinite(got).all().item() and torch.count_nonzero(got).item() == 0
        records.append(
            {
                "chunks": chunks,
                "passed": True,
                "max_abs_vs_baseline": maximum_error,
                "reference_tokens": tokens,
                "graph_input_updates": 2,
                "empty_selected_zero": True,
            }
        )
    return {
        "name": name,
        "fp8": fp8,
        "lengths": lengths,
        "prefixes": prefixes,
        "passed": True,
        "candidates": records,
    }


def time_case(name, lengths, prefixes, *, fp8):
    import torch

    case = make_case(lengths, prefixes, fp8=fp8, seed=71)
    # Independent KV allocations exceed MI355X LLC. Both arms traverse them
    # in the same order; include every split's merge in its captured graph.
    bytes_per_kv = sum(case[k].numel() * case[k].element_size() for k in ("k", "v"))
    rotation = math.ceil(512 * 1024**2 / bytes_per_kv)
    cases = [case]
    for _ in range(rotation - 1):
        cases.append({**case, "k": case["k"].clone(), "v": case["v"].clone()})
    records = []
    for chunks in (1, 2, 4, 8):
        runs = [candidate(c, chunks) for c in cases]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for c, run in zip(cases, runs):
                expected, got = baseline(c), run()
                torch.testing.assert_close(got, expected, atol=0.002, rtol=0.02)
        torch.cuda.current_stream().wait_stream(stream)
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        with torch.cuda.graph(graphs[0], stream=stream):
            for c in cases:
                baseline(c)
        with torch.cuda.graph(graphs[1], stream=stream):
            for run in runs:
                run()
        for _ in range(3):
            for graph in graphs:
                graph.replay()
        samples = [[], []]
        for round_index in range(6):
            order = (0, 1) if round_index % 2 == 0 else (1, 0)
            for arm in order:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                    enable_timing=True
                )
                begin.record()
                for _ in range(3):
                    graphs[arm].replay()
                end.record()
                end.synchronize()
                samples[arm].append(begin.elapsed_time(end) * 1000 / (3 * rotation))
        medians = [statistics.median(s) for s in samples]
        records.append(
            {
                "chunks": chunks,
                "passed": True,
                "baseline_samples_us": samples[0],
                "candidate_samples_us": samples[1],
                "baseline_median_us": medians[0],
                "candidate_median_us": medians[1],
                "speedup": medians[0] / medians[1],
            }
        )
    return {
        "name": name,
        "fp8": fp8,
        "lengths": lengths,
        "prefixes": prefixes,
        "rotation_count": rotation,
        "rotation_bytes": bytes_per_kv * rotation,
        "passed": True,
        "candidates": records,
    }


def validate_report(report, *, source_sha):
    """Reject incomplete, mismatched, or non-finite GPU probe evidence."""
    if report.get("source_sha") != source_sha or report.get("passed") is not True:
        raise ValueError("Probe failed or source revision differs")
    if report.get("gqa_heads") != 16 or "MI355" not in report.get("device", ""):
        raise ValueError("Expected the TP4 head geometry on MI355X")
    expected_checks = {
        (name, fp8) for name, _, _ in case_specs() for fp8 in (False, True)
    }
    expected_timings = {
        (name, fp8) for name, _, _ in case_specs()[2:] for fp8 in (False, True)
    }
    for section, expected in (
        ("checks", expected_checks),
        ("timings", expected_timings),
    ):
        rows = report.get(section, [])
        if (
            len(rows) != len(expected)
            or {(row["name"], row["fp8"]) for row in rows} != expected
        ):
            raise ValueError(f"Incomplete {section} coverage")
        for row in rows:
            spec = next(spec for spec in case_specs() if spec[0] == row["name"])
            if (
                row.get("passed") is not True
                or tuple(row["lengths"]) != spec[1]
                or tuple(row["prefixes"]) != spec[2]
            ):
                raise ValueError("Invalid case geometry or failed case")
            candidates = row.get("candidates", [])
            if len(candidates) != 4 or {c["chunks"] for c in candidates} != {
                1,
                2,
                4,
                8,
            }:
                raise ValueError("Missing partition candidate")
            for candidate in candidates:
                if candidate.get("passed") is not True:
                    raise ValueError("Candidate did not pass")
                if section == "checks":
                    error = candidate["max_abs_vs_baseline"]
                    if (
                        not math.isfinite(error)
                        or error < 0
                        or candidate["graph_input_updates"] != 2
                        or candidate["empty_selected_zero"] is not True
                        or not candidate["reference_tokens"]
                    ):
                        raise ValueError("Missing correctness or graph replay evidence")
                else:
                    if (
                        row["rotation_count"] <= 1
                        or row["rotation_bytes"] < 512 * 1024**2
                    ):
                        raise ValueError("Insufficient KV rotation")
                    for arm in ("baseline", "candidate"):
                        samples = candidate[f"{arm}_samples_us"]
                        if len(samples) != 6 or any(
                            not math.isfinite(x) or x <= 0 for x in samples
                        ):
                            raise ValueError("Invalid GPU event timing samples")
                        if not math.isclose(
                            statistics.median(samples),
                            candidate[f"{arm}_median_us"],
                            rel_tol=1e-9,
                        ):
                            raise ValueError("Timing median does not reproduce")
                    ratio = (
                        candidate["baseline_median_us"]
                        / candidate["candidate_median_us"]
                    )
                    if not math.isclose(ratio, candidate["speedup"], rel_tol=1e-9):
                        raise ValueError("Speedup does not reproduce")
    return report


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.get_device_properties(
        0
    ).gcnArchName.startswith("gfx950"):
        raise RuntimeError("This experiment requires gfx950 ROCm")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "source_sha": os.environ["GITHUB_SHA"],
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "gqa_heads": 16,
        "passed": False,
        "checks": [],
        "timings": [],
        "scope": "Unprofiled single-GPU kernel/merge timings, not model throughput. Rotated allocated KV exceeds 512 MiB; sparse reads touch a subset.",
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        for fp8 in (False, True):
            for name, lengths, prefixes in case_specs():
                result = check_case(name, lengths, prefixes, fp8=fp8)
                report["checks"].append(result)
                save()
                print(
                    json.dumps({"correctness": name, "fp8": fp8, "passed": True}),
                    flush=True,
                )
        for fp8 in (False, True):
            for name, lengths, prefixes in case_specs()[2:]:
                result = time_case(name, lengths, prefixes, fp8=fp8)
                report["timings"].append(result)
                save()
                print(json.dumps(result), flush=True)
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
