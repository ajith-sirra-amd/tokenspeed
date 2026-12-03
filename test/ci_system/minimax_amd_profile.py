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

"""A short unprofiled C4 workload followed by a bounded TP8 kernel capture."""

from __future__ import annotations

import csv
import gzip
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def summarize_kernels(paths: list[Path], *, expected_ranks: int) -> dict:
    """Sum device kernel durations across ranks, excluding CPU and copy events."""
    totals = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    ranks = set()
    for path in paths:
        match = re.search(r"-TP(\d+)\.trace\.json\.gz$", path.name)
        if match is None or int(match[1]) in ranks:
            raise ValueError(f"Unexpected or duplicate TP trace: {path}")
        ranks.add(int(match[1]))
        with gzip.open(path, "rt") as source:
            events = json.load(source)["traceEvents"]
        kernels = [
            e
            for e in events
            if e.get("cat") == "kernel" and e.get("ph") == "X" and e.get("dur", 0) > 0
        ]
        if not kernels:
            raise ValueError(
                f"No GPU kernel events in {path}; CPU spans are insufficient"
            )
        for kernel in kernels:
            item = totals[kernel["name"]]
            item["calls"] += 1
            item["total_us"] += kernel["dur"]
    if ranks != set(range(expected_ranks)):
        raise ValueError(
            f"Expected TP ranks 0..{expected_ranks - 1}, got {sorted(ranks)}"
        )
    total = sum(v["total_us"] for v in totals.values())
    rows = [
        {
            "kernel": name,
            "calls": value["calls"],
            "total_ms": value["total_us"] / 1000,
            "mean_us": value["total_us"] / value["calls"],
            "percent_kernel_time": 100 * value["total_us"] / total,
        }
        for name, value in sorted(totals.items(), key=lambda kv: -kv[1]["total_us"])
    ]
    return {
        "scope": "Summed GPU kernel durations across TP ranks; not wall time.",
        "tp_ranks": sorted(ranks),
        "total_kernel_ms": total / 1000,
        "top_10": rows[:10],
        "all_kernels": rows,
    }


def profile_server(base: str, output: Path, *, hardware: str) -> None:
    from test.ci_system.minimax_amd_smoke import request_json

    prompt = (
        "Explain why Earth has seasons and how they differ between its two "
        "hemispheres. Use approximately 150 words."
    )

    def workload(*, requests: int, max_tokens: int) -> dict:
        def send(index: int) -> dict:
            before = time.monotonic()
            response = request_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "minimax-m3.1-flash",
                    "messages": [
                        {"role": "user", "content": f"Case {index}. {prompt}"}
                    ],
                    "temperature": 0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                },
                timeout=300,
            )
            if response["usage"]["completion_tokens"] <= 0:
                raise ValueError("Profiling workload returned no generated tokens")
            return {"elapsed_seconds": time.monotonic() - before, "response": response}

        before = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(send, range(requests)))
        elapsed = time.monotonic() - before
        generated = sum(r["response"]["usage"]["completion_tokens"] for r in results)
        return {
            "hardware": hardware,
            "concurrency": 4,
            "request_count": requests,
            "max_tokens": max_tokens,
            "elapsed_seconds": elapsed,
            "generated_tokens": generated,
            "output_tokens_per_second": generated / elapsed,
            "requests": results,
        }

    baseline = workload(requests=8, max_tokens=64)
    baseline["scope"] = (
        "Short unprofiled chat workload; not a tuned throughput benchmark."
    )
    (output / "unprofiled-throughput.json").write_text(json.dumps(baseline, indent=2))
    trace_dir = output / "traces"
    capture = {
        "output_dir": str(trace_dir),
        "activities": ["CPU", "GPU"],
        "num_steps": 12,
        "with_stack": False,
        "record_shapes": True,
        "profile_id": f"minimax-{hardware.lower()}",
    }
    (output / "profile-command.json").write_text(json.dumps(capture, indent=2))
    response = request_json(f"{base}/start_profile", capture, timeout=120)
    (output / "profile-start.json").write_text(json.dumps(response, indent=2))
    if response.get("success") is False:
        raise RuntimeError(f"Profiler rejected capture: {response}")
    results = workload(requests=4, max_tokens=32)
    results["scope"] = "Profiled requests; their timings are not baseline performance."
    (output / "profile-requests.json").write_text(json.dumps(results, indent=2))
    # Step-bounded captures stop automatically. Explicitly flush only if
    # early EOS ended the workload before all eight traces were produced.
    if len(list(trace_dir.glob("*.trace.json.gz"))) != 8:
        stopped = request_json(f"{base}/stop_profile", {}, timeout=300)
        (output / "profile-stop.json").write_text(json.dumps(stopped, indent=2))
    summary = summarize_kernels(
        sorted(trace_dir.glob("*.trace.json.gz")), expected_ranks=8
    )
    summary["hardware"] = hardware
    summary["capture"] = (
        "First 12 forwards after warmup; may include prefill and decode."
    )
    (output / "kernel-summary.json").write_text(json.dumps(summary, indent=2))
    with (output / "top-10-kernels.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary["top_10"][0]))
        writer.writeheader()
        writer.writerows(summary["top_10"])
    print(
        json.dumps(
            {
                "unprofiled_output_tps": baseline["output_tokens_per_second"],
                "top_10": summary["top_10"],
            }
        ),
        flush=True,
    )
