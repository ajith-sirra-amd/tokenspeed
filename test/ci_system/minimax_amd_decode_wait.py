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

"""Compare native four-rank decode with idle, GPU-only and CPU+GPU profilers."""

from __future__ import annotations

import json
import random
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from test.ci_system.minimax_amd_profile import (
    check_profile_started,
    read_completion_stream,
    require_pure_windows,
    retain_stage_traces,
    runtime_inventory,
    summarize_forwards,
    summarize_kernels,
)

MODES = {"idle": [], "proton": ["PROTON"], "cpu_proton": ["CPU", "PROTON"]}


def summarize_wave(rows: list[dict], *, wave_start: float, all_ready: float) -> dict:
    """Report request timing, rejecting windows without a common decode overlap."""
    if not rows or all_ready <= wave_start:
        raise ValueError("A wave must have requests and a positive ready interval")
    for row in rows:
        if not wave_start <= row["started"] < row["first_token"] <= all_ready:
            raise ValueError("Invalid first-token ordering")
        if row["completed"] <= all_ready:
            raise ValueError("A request finished before the common decode window")
    end = max(row["completed"] for row in rows)
    return {
        "requests": len(rows),
        "wave_seconds": end - wave_start,
        "all_ready_after_seconds": all_ready - wave_start,
        "common_decode_tail_seconds": end - all_ready,
        "median_request_seconds": statistics.median(
            row["completed"] - row["started"] for row in rows
        ),
        "median_ttft_seconds": statistics.median(
            row["first_token"] - row["started"] for row in rows
        ),
        "fixed_wave_output_tokens_per_second": sum(
            row["response"]["usage"]["completion_tokens"] for row in rows
        )
        / (end - wave_start),
    }


def run_decode_wait_probe(
    base: str, output: Path, model_path: Path, *, tp: int
) -> None:
    from test.ci_system.minimax_amd_smoke import request_json

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    allowed = sorted(
        set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    )
    rng = random.Random(42)
    prefix = rng.choices(allowed, k=131072)
    prompts = [prefix + rng.choices(allowed, k=1024) for _ in range(16)]
    output_tokens = 1024
    report = {
        "scope": "Fixed-length four-rank decode diagnostic, not AgentX throughput. Profiling tools remain registered in idle mode. Identical fully warmed prompts isolate decode and avoid unequal suffix-cache reuse between modes.",
        "tp": tp,
        "input_tokens": 132096,
        "output_tokens": output_tokens,
        "concurrencies": [4, 8, 16],
        "rounds": 2,
        "profile_steps": 4,
        "results": [],
    }
    (output / "decode-wait-runtime.json").write_text(
        json.dumps(runtime_inventory(), indent=2)
    )

    def save() -> None:
        (output / "decode-wait-summary.json").write_text(json.dumps(report, indent=2))

    def payload(prompt: list[int], tokens: int) -> dict:
        return {
            "model": "minimax-m3.1-flash",
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": tokens,
            "min_tokens": tokens,
            "ignore_eos": True,
        }

    def complete(prompt: list[int], tokens: int) -> dict:
        response = request_json(
            f"{base}/v1/completions", payload(prompt, tokens), timeout=120
        )
        if (
            response["usage"]["prompt_tokens"] != len(prompt)
            or response["usage"]["completion_tokens"] != tokens
        ):
            raise ValueError("Warmup did not preserve token lengths")
        return response["usage"]

    # Warm prefix and every exact prompt before measuring any profiling mode.
    complete(prefix, 1)
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda prompt: complete(prompt, 16), prompts))
    save()
    for concurrency in report["concurrencies"]:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(lambda prompt: complete(prompt, 16), prompts[:concurrency]))
        for repeat in range(report["rounds"]):
            order = list(MODES) if repeat == 0 else list(reversed(MODES))
            for mode in order:
                wave_dir = output / f"decode-wait-c{concurrency}-r{repeat}-{mode}"
                wave_dir.mkdir()
                first_tokens = Queue()

                def stream(prompt: list[int]) -> dict:
                    started = time.monotonic()
                    first_at = None

                    def first_token() -> None:
                        nonlocal first_at
                        first_at = time.monotonic()
                        first_tokens.put(None)

                    data = {
                        **payload(prompt, output_tokens),
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                    request = urllib.request.Request(
                        f"{base}/v1/completions",
                        data=json.dumps(data).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    try:
                        with urllib.request.urlopen(request, timeout=120) as response:
                            result = read_completion_stream(
                                response, first_token=first_token
                            )
                        if (
                            result["usage"]["prompt_tokens"] != len(prompt)
                            or result["usage"]["completion_tokens"] != output_tokens
                        ):
                            raise ValueError("Measured request changed token lengths")
                        return {
                            "started": started,
                            "first_token": first_at,
                            "completed": time.monotonic(),
                            "response": result,
                        }
                    except Exception as exc:
                        if first_at is None:
                            first_tokens.put(exc)
                        raise

                started_profile = False
                drained = False
                all_ready = None
                wave_start = time.monotonic()
                profile_api_seconds = 0.0
                try:
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [
                            pool.submit(stream, prompt)
                            for prompt in prompts[:concurrency]
                        ]
                        for _ in range(concurrency):
                            error = first_tokens.get(timeout=120)
                            if error is not None:
                                raise RuntimeError(
                                    "Request failed before common decode window"
                                ) from error
                        all_ready = time.monotonic()
                        if mode != "idle":
                            capture = {
                                "output_dir": str(wave_dir / "capture"),
                                "activities": MODES[mode],
                                "num_steps": 4,
                                "profile_by_stage": False,
                                "with_stack": False,
                                "record_shapes": mode == "cpu_proton",
                            }
                            (wave_dir / "profile-command.json").write_text(
                                json.dumps(capture, indent=2)
                            )
                            begin = time.monotonic()
                            response = request_json(
                                f"{base}/start_profile", capture, timeout=120
                            )
                            check_profile_started(response)
                            started_profile = True
                            profile_api_seconds = time.monotonic() - begin
                        rows = [future.result() for future in futures]
                        drained = True
                finally:
                    if started_profile and not drained:
                        # Normal captures stop after four steps. On a failed wave,
                        # disarm an unfinished capture; serving cleanup follows.
                        stopped = request_json(f"{base}/stop_profile", {}, timeout=120)
                        (wave_dir / "profile-stop.json").write_text(
                            json.dumps(stopped, indent=2)
                        )
                (wave_dir / "requests.json").write_text(json.dumps(rows, indent=2))
                timing = summarize_wave(
                    rows, wave_start=wave_start, all_ready=all_ready
                )
                if mode != "idle":
                    if (
                        min(row["completed"] for row in rows)
                        <= all_ready + profile_api_seconds
                    ):
                        raise ValueError(
                            "A request completed before profiler start returned"
                        )
                    traces = wave_dir / "traces"
                    retain_stage_traces(wave_dir / "capture", traces, stage="DECODE")
                    summary = summarize_kernels(
                        sorted(traces.glob("*.proton.chrome_trace")),
                        expected_ranks=tp,
                        expected_stages=("DECODE",),
                    )
                    (wave_dir / "kernel-summary.json").write_text(
                        json.dumps(summary, indent=2)
                    )
                    if mode == "cpu_proton":
                        forwards = summarize_forwards(
                            sorted(traces.glob("*.trace.json.gz")),
                            expected_ranks=tp,
                            expected_stages=("DECODE",),
                        )
                        (wave_dir / "forward-summary.json").write_text(
                            json.dumps(forwards, indent=2)
                        )
                        require_pure_windows(forwards)
                        if any(
                            len(c["forwards"]) != 4
                            or any(
                                f["scheduled_requests"] != concurrency
                                for f in c["forwards"]
                            )
                            for c in forwards["captures"]
                        ):
                            raise ValueError(
                                "Expected four full-concurrency decode forwards per rank"
                            )
                result = {
                    "mode": mode,
                    "repeat": repeat,
                    "concurrency": concurrency,
                    "profile_start_api_seconds": profile_api_seconds,
                    **timing,
                }
                report["results"].append(result)
                save()
                print(json.dumps(result), flush=True)
    report["complete"] = True
    save()
