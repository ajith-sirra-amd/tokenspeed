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

"""Capture prefill and decode kernels while reading a 128K cached prefix."""

from __future__ import annotations

import csv
import gzip
import json
import random
import re
import shutil
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil


def runtime_inventory() -> list[dict]:
    """Inspect our serving children, retaining only profiler settings and libraries."""
    records = []
    for process in psutil.Process().children(recursive=True):
        try:
            environment = process.environ()
            libraries = sorted(
                {
                    mapping.path
                    for mapping in process.memory_maps()
                    if any(
                        name in mapping.path
                        for name in (
                            "libamdhip",
                            "libhsa-runtime",
                            "roctracer",
                            "rocprofiler",
                            "libtorch",
                            "memory_saver",
                        )
                    )
                }
            )
            records.append(
                {
                    "pid": process.pid,
                    "name": process.name(),
                    "environment": {
                        name: environment.get(name)
                        for name in (
                            "HSA_TOOLS_DISABLE_REGISTER",
                            "ROCPROFILER_REGISTER_ENABLED",
                            "ROCP_TOOL_LIBRARIES",
                            "KINETO_LOG_LEVEL",
                            "LD_PRELOAD",
                        )
                    },
                    "libraries": libraries,
                }
            )
        except psutil.NoSuchProcess:
            # A short-lived helper may exit between discovery and inspection.
            continue
    return records


def check_profile_started(response: dict) -> None:
    """Require the gateway to start profiling on our one engine replica."""
    if (
        response["status"] != "success"
        or response["total_workers"] != 1
        or response["workers_profiled"] != 1
    ):
        raise RuntimeError(f"Profiler did not start on the engine: {response}")


def read_trace(path: Path) -> tuple[list[dict], int]:
    """Read events, repairing only ROCm's unescaped forward annotation in a copy."""
    if path.name.endswith(".proton.chrome_trace"):
        return json.loads(path.read_text())["traceEvents"], 0
    with gzip.open(path, "rt") as source:
        raw = source.read()
    try:
        return json.loads(raw)["traceEvents"], 0
    except json.JSONDecodeError:
        # This image's Kineto exporter writes embedded metadata quotes without
        # escaping them. Validate that metadata before changing its JSON string.
        pattern = re.compile(
            r'^(\s*"name": )"(tokenspeed\.forward\.v1:.*)",$', re.MULTILINE
        )

        def escape_annotation(match: re.Match) -> str:
            metadata = json.loads(match[2].removeprefix("tokenspeed.forward.v1:"))
            if not isinstance(metadata, dict):
                raise ValueError("Forward annotation metadata must be an object")
            return f"{match[1]}{json.dumps(match[2])},"

        repaired, count = pattern.subn(escape_annotation, raw)
        if not count:
            raise
        # Unrelated corruption still fails; never reinterpret CPU spans as GPU
        # kernels or manufacture missing trace events.
        events = json.loads(repaired)["traceEvents"]
        destination = path.parent / "repaired" / path.name
        destination.parent.mkdir(exist_ok=True)
        with gzip.open(destination, "wt") as sink:
            sink.write(repaired)
        return events, count


def summarize_kernels(
    paths: list[Path], *, expected_ranks: int, expected_stages: tuple[str, ...]
) -> dict:
    """Sum device kernel durations across ranks, excluding CPU and copy events."""
    totals = defaultdict(lambda: {"calls": 0, "total_us": 0.0})
    captures = set()
    repaired_traces = {}
    for path in paths:
        match = re.search(
            r"-TP(\d+)(?:-(EXTEND|DECODE))?"
            r"(?:\.trace\.json\.gz|\.proton\.chrome_trace)$",
            path.name,
        )
        if match is None or (int(match[1]), match[2] or "") in captures:
            raise ValueError(f"Unexpected or duplicate TP trace: {path}")
        captures.add((int(match[1]), match[2] or ""))
        events, repaired_annotations = read_trace(path)
        if repaired_annotations:
            repaired_traces[path.name] = repaired_annotations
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
    expected = {
        (rank, stage) for rank in range(expected_ranks) for stage in expected_stages
    }
    if captures != expected:
        raise ValueError(
            f"Expected TP ranks and stages {sorted(expected)}, got {sorted(captures)}"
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
        "tp_ranks": sorted({rank for rank, _ in captures}),
        "stages": list(expected_stages),
        "repaired_annotation_counts": repaired_traces,
        "total_kernel_ms": total / 1000,
        "top_10": rows[:10],
        "all_kernels": rows,
    }


def summarize_forwards(
    paths: list[Path], *, expected_ranks: int, expected_stages: tuple[str, ...]
) -> dict:
    """Retain scheduled batch metadata from CPU spans separately from GPU time."""
    captures = {}
    repaired_traces = {}
    for path in paths:
        match = re.search(r"-TP(\d+)-(EXTEND|DECODE)\.trace\.json\.gz$", path.name)
        if match is None or (int(match[1]), match[2]) in captures:
            raise ValueError(f"Unexpected or duplicate CPU trace: {path}")
        events, repaired = read_trace(path)
        if repaired:
            repaired_traces[path.name] = repaired
        forwards = []
        for event in sorted(events, key=lambda e: e.get("ts", 0)):
            name = event.get("name", "")
            if not name.startswith("tokenspeed.forward.v1:") or event.get("ph") != "X":
                continue
            metadata = json.loads(name.removeprefix("tokenspeed.forward.v1:"))
            request_ids = metadata["request_ids"]
            num_extends = metadata["num_extends"]
            if (
                not isinstance(request_ids, list)
                or not request_ids
                or type(num_extends) is not int
                or not 0 <= num_extends <= len(request_ids)
            ):
                raise ValueError(f"Invalid scheduled batch in {path}")
            for field, size in (
                ("input_lengths", len(request_ids)),
                ("prefill_lengths", len(request_ids)),
                ("extend_prefix_lens", num_extends),
            ):
                values = metadata[field]
                if (
                    not isinstance(values, list)
                    or len(values) != size
                    or any(type(value) is not int or value < 0 for value in values)
                ):
                    raise ValueError(f"Invalid {field} in {path}")
            forwards.append(
                {
                    "timestamp_us": event["ts"],
                    "scheduled_requests": len(request_ids),
                    **metadata,
                }
            )
        modes = ("EXTEND", "MIXED") if match[2] == "EXTEND" else ("DECODE",)
        if not any(forward["mode"] in modes for forward in forwards):
            raise ValueError(f"No {match[2]} forward annotations in {path}")
        captures[(int(match[1]), match[2])] = forwards
    expected = {
        (rank, stage) for rank in range(expected_ranks) for stage in expected_stages
    }
    if set(captures) != expected:
        raise ValueError(
            f"Expected CPU ranks and stages {sorted(expected)}, got {sorted(captures)}"
        )
    return {
        "scope": (
            "CPU annotations describe scheduled requests and input lengths. "
            "They do not record graph padding, device sequence lengths or kernel "
            "launch grids. CPU spans do not contribute to GPU kernel timings."
        ),
        "repaired_annotation_counts": repaired_traces,
        "captures": [
            {"rank": rank, "stage": stage, "forwards": forwards}
            for (rank, stage), forwards in sorted(captures.items())
        ],
    }


def profile_step_budget(
    *, concurrency: int, new_tokens: int, prefill_chunk_size: int, max_steps: int
) -> int:
    """Cap the capture to one wave's prefill work; retain actual counts in traces."""
    if any(
        type(value) is not int or value <= 0
        for value in (concurrency, new_tokens, prefill_chunk_size, max_steps)
    ):
        raise ValueError("Profile dimensions and step limit must be positive integers")
    tokens = concurrency * new_tokens
    return min(max_steps, (tokens + prefill_chunk_size - 1) // prefill_chunk_size)


def require_separate_stages(forwards: dict, *, concurrency: int) -> None:
    """Reject mixed windows and decode captures below the requested batch size."""
    for capture in forwards["captures"]:
        stage = capture["stage"]
        for forward in capture["forwards"]:
            if forward["mode"] != stage:
                raise ValueError(f"Interleaved {forward['mode']} in {stage} capture")
            count = forward["scheduled_requests"]
            if stage == "EXTEND" and forward["num_extends"] != count:
                raise ValueError("Prefill capture contains decoding requests")
            if stage == "DECODE" and (
                forward["num_extends"] != 0 or count != concurrency
            ):
                raise ValueError(f"Decode capture did not preserve C{concurrency}")


def stream_profile_request(
    base: str, prompt: list[int], max_tokens: int, started: threading.Event
) -> dict:
    """Signal readiness only after generated content arrives, then drain the SSE."""
    from test.ci_system.minimax_amd_paths import check_usage, stream_events

    body = {
        "model": "minimax-m3.1-flash",
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
        "min_tokens": max_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        f"{base}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    before = time.monotonic()
    usage = None
    finished = False
    with urllib.request.urlopen(request, timeout=180) as response:
        for event in stream_events(response):
            if any(choice.get("text") for choice in event.get("choices", [])):
                started.set()
            if event.get("usage"):
                usage = event["usage"]
            finished |= any(
                choice.get("finish_reason") == "length"
                for choice in event.get("choices", [])
            )
    if usage is None or not finished or not started.is_set():
        raise ValueError("Profile stream omitted content, usage or the length limit")
    check_usage(usage, prompt_tokens=len(prompt), output_tokens=max_tokens)
    return {"elapsed_seconds": time.monotonic() - before, "usage": usage}


def wait_for_decode_wave(futures, started, *, timeout: float) -> None:
    """All requests must be generating, with none already finished or failed."""
    deadline = time.monotonic() + timeout
    while True:
        for future in futures:
            if future.done():
                future.result()  # Preserve an actual client failure.
                raise ValueError("A request finished before the decode capture")
        if all(event.is_set() for event in started):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("The full decode wave did not produce content")
        time.sleep(0.01)


def collect_stage_traces(raw: Path, destination: Path, *, stage: str, tp: int) -> None:
    """Keep raw traces and copy explicitly delimited windows with stage labels."""
    for suffix in (".trace.json.gz", ".proton.chrome_trace"):
        paths = sorted(raw.glob(f"*{suffix}"))
        ranks = set()
        for path in paths:
            match = re.fullmatch(r"(.+-TP(\d+))" + re.escape(suffix), path.name)
            if match is None or int(match[2]) in ranks:
                raise ValueError(f"Unexpected raw trace: {path}")
            ranks.add(int(match[2]))
            target = destination / f"{match[1]}-{stage}{suffix}"
            if target.exists():
                raise ValueError(f"Refusing to overwrite trace: {target}")
            shutil.copyfile(path, target)
        if ranks != set(range(tp)):
            raise ValueError(f"Missing {stage} ranks for {suffix}: {ranks}")


def profile_server(
    base: str,
    output: Path,
    model_path: Path,
    *,
    hardware: str,
    tp: int,
    concurrency: int,
    prefill_chunk_size: int,
) -> None:
    from test.ci_system.minimax_amd_smoke import request_json

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    allowed = sorted(
        set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    )
    rng = random.Random(42)
    prefix_tokens = 131072
    input_tokens = prefix_tokens + 1024
    profile_output_tokens = 512
    capture_steps = profile_step_budget(
        concurrency=concurrency,
        new_tokens=input_tokens - prefix_tokens,
        prefill_chunk_size=prefill_chunk_size,
        max_steps=12,
    )
    prefix = rng.choices(allowed, k=prefix_tokens)
    plan = {
        "hardware": hardware,
        "tp": tp,
        "concurrency": concurrency,
        "input_tokens": input_tokens,
        "shared_prefix_tokens": prefix_tokens,
        "profiler": "proton+cpu",
        "profile_output_tokens": profile_output_tokens,
        "prefill_chunk_size": prefill_chunk_size,
        "decode_commit_steps": capture_steps,
        "scope": (
            "Separate prefill-only and fully admitted decode waves reading a "
            "128K shared prefix. Prefill requests produce one token; decode "
            f"stops after {capture_steps} committed forwards at C{concurrency}. "
            "Actual counts are retained; diagnostic, not benchmark throughput."
        ),
    }
    (output / "profile-workload.json").write_text(json.dumps(plan, indent=2))

    def send(prompt: list[int], max_tokens: int) -> dict:
        before = time.monotonic()
        response = request_json(
            f"{base}/v1/completions",
            {
                "model": "minimax-m3.1-flash",
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": max_tokens,
                "min_tokens": max_tokens,
                "ignore_eos": True,
            },
            timeout=900,
        )
        if (
            response["usage"]["prompt_tokens"] != len(prompt)
            or response["usage"]["completion_tokens"] != max_tokens
        ):
            raise ValueError("Profile request did not preserve token lengths")
        return {"elapsed_seconds": time.monotonic() - before, "response": response}

    def prompts() -> list[list[int]]:
        return [
            prefix + rng.choices(allowed, k=input_tokens - prefix_tokens)
            for _ in range(concurrency)
        ]

    def workload(inputs: list[list[int]], max_tokens: int) -> list[dict]:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return list(pool.map(lambda prompt: send(prompt, max_tokens), inputs))

    # Warm the common prefix and high-concurrency kernels outside the capture.
    send(prefix, 1)
    warmup = workload(prompts(), 16)
    (output / "profile-warmup.json").write_text(json.dumps(warmup, indent=2))
    (output / "profile-runtime.json").write_text(
        json.dumps(runtime_inventory(), indent=2)
    )
    trace_dir = output / "traces"
    trace_dir.mkdir()
    commands = {}

    def start(stage: str, num_steps: int | None) -> Path:
        raw = output / "raw-traces" / stage
        capture = {
            "output_dir": str(raw),
            "activities": ["CPU", "PROTON"],
            "num_steps": num_steps,
            "profile_by_stage": False,
            "with_stack": False,
            "record_shapes": True,
        }
        commands[stage] = capture
        (output / "profile-command.json").write_text(json.dumps(commands, indent=2))
        response = request_json(f"{base}/start_profile", capture, timeout=120)
        (output / f"profile-start-{stage}.json").write_text(
            json.dumps(response, indent=2)
        )
        check_profile_started(response)
        return raw

    # One output token retires every prefill request without a decode forward.
    # Keep the complete wave, then explicitly close this independent window.
    inputs = prompts()
    raw = start("EXTEND", None)
    prefill_results = workload(inputs, 1)
    response = request_json(f"{base}/stop_profile", {}, timeout=120)
    (output / "profile-stop-EXTEND.json").write_text(json.dumps(response, indent=2))
    if response["status"] != "success":
        raise RuntimeError(f"Prefill profiler did not stop: {response}")
    collect_stage_traces(raw, trace_dir, stage="EXTEND", tp=tp)

    # The exact prompts are now cached. Wait for generated content from every
    # stream before starting a second window; no new requests arrive during it.
    # The CPU trace independently requires pure decode at the requested batch.
    started = [threading.Event() for _ in inputs]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                stream_profile_request, base, prompt, profile_output_tokens, event
            )
            for prompt, event in zip(inputs, started, strict=True)
        ]
        wait_for_decode_wave(futures, started, timeout=60)
        # The runtime counts completed commits, not upcoming launches. Keep
        # actual forward annotations: pipelining may launch work ahead of a commit.
        raw = start("DECODE", capture_steps)
        decode_results = [future.result() for future in futures]
    collect_stage_traces(raw, trace_dir, stage="DECODE", tp=tp)
    (output / "profile-requests.json").write_text(
        json.dumps({"EXTEND": prefill_results, "DECODE": decode_results}, indent=2)
    )
    forwards = summarize_forwards(
        sorted(trace_dir.glob("*.trace.json.gz")),
        expected_ranks=tp,
        expected_stages=("EXTEND", "DECODE"),
    )
    (output / "forward-summary.json").write_text(json.dumps(forwards, indent=2))
    require_separate_stages(forwards, concurrency=concurrency)
    paths = sorted(trace_dir.glob("*.proton.chrome_trace"))
    summary = summarize_kernels(
        paths, expected_ranks=tp, expected_stages=("EXTEND", "DECODE")
    )
    summary.update(plan)
    summary["by_stage"] = {
        stage: summarize_kernels(
            [p for p in paths if p.name.endswith(f"-{stage}.proton.chrome_trace")],
            expected_ranks=tp,
            expected_stages=(stage,),
        )
        for stage in ("EXTEND", "DECODE")
    }
    (output / "kernel-summary.json").write_text(json.dumps(summary, indent=2))
    for suffix, report in [
        ("", summary),
        *[
            (f"-{stage.lower()}", report)
            for stage, report in summary["by_stage"].items()
        ],
    ]:
        with (output / f"top-10-kernels{suffix}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(report["top_10"][0]))
            writer.writeheader()
            writer.writerows(report["top_10"])
    print(
        json.dumps({"top_10": summary["top_10"], "by_stage": summary["by_stage"]}),
        flush=True,
    )
