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

"""Run AgentX with an audited corpus and recorded worker-initialization repair."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import signal
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from http.client import HTTPException
from importlib.metadata import version
from pathlib import Path

CLIENT_VERSION = "1.0.14"
DATASET = "semianalysisai/cc-traces-weka-062126"
DATASET_ALIAS = "semianalysis_cc_traces_weka_062126"
DATASET_REVISION = "23f152f6f0f9399a85901b89a6458def0ef16729"
DATASET_SHA256 = "29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276"
CLIENT_ROOT = Path("/runner-env/agentx")
DURATION_SECONDS = 3600


def audit_request_records(
    path: Path, *, offset: int, complete: bool
) -> tuple[int, dict]:
    """Reject failed warmup/profiling requests, including parser-side failures.

    The live progress counter can omit failures discovered by record processors.
    Read complete JSONL records only; a partially flushed line waits for the next
    observation, but cannot be accepted after the client exits.
    """
    counts = {"warmup": 0, "profiling": 0}
    if not path.is_file():
        if complete:
            raise ValueError("AgentX exited without request records")
        return offset, counts
    with path.open("rb") as stream:
        if stream.seek(0, os.SEEK_END) < offset:
            raise ValueError("AgentX request log was truncated during replay")
        stream.seek(offset)
        while line := stream.readline(1048577):
            if len(line) > 1048576:
                raise ValueError("AgentX request record exceeds diagnostic limit")
            if not line.endswith(b"\n"):
                if complete:
                    raise ValueError("AgentX exited with an incomplete request record")
                break
            row = json.loads(line)
            metadata = row["metadata"]
            phase = metadata["benchmark_phase"]
            if phase not in counts:
                raise ValueError(f"Unreviewed AgentX request phase: {phase}")
            if (
                row.get("error")
                or metadata["was_cancelled"]
                or metadata["context_overflow_skip"]
            ):
                raise ValueError(
                    f"AgentX {phase} request failed: {metadata['x_request_id']}; "
                    f"error={row.get('error')}, cancelled={metadata['was_cancelled']}, "
                    f"context_overflow={metadata['context_overflow_skip']}"
                )
            counts[phase] += 1
            offset = stream.tell()
    return offset, counts


def client_progress(
    log_path: Path, *, offset: int, metrics_url: str
) -> tuple[dict, int]:
    """Read bounded diagnostic tails; unavailable telemetry must not stop replay."""
    with log_path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        # A verbose client must not flood the Actions log. Keep the source log
        # intact and say explicitly when this progress sample omits bytes.
        start = max(min(offset, size), size - 16384)
        stream.seek(start)
        tail = stream.read(16384).decode("utf-8", errors="replace")
        next_offset = stream.tell()
    progress = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "client_log_bytes": size,
        "omitted_log_bytes": max(0, start - offset),
        "client_log_tail": tail,
    }
    names = {
        "tokenspeed:num_requests_running",
        "tokenspeed:num_requests_waiting",
        "tokenspeed:num_requests_inflight",
        "tokenspeed:prompt_tokens_total",
        "tokenspeed:completion_tokens_total",
        "tokenspeed:num_resident_kv_tokens",
        "tokenspeed:num_free_tokens",
    }
    try:
        with urllib.request.urlopen(metrics_url, timeout=2) as response:
            metrics = response.read(1048577)
        if len(metrics) > 1048576:
            raise ValueError("Metrics response exceeds diagnostic limit")
        progress["server_metrics"] = [
            line
            for line in metrics.decode("utf-8").splitlines()
            if line.split("{", 1)[0].split(" ", 1)[0] in names
        ]
    except (OSError, HTTPException, ValueError) as exc:
        # These are observations, never benchmark results or readiness gates.
        progress["metrics_error"] = str(exc)
    return progress, next_offset


def wait_for_client(
    process: subprocess.Popen,
    output: Path,
    *,
    metrics_url: str,
    timeout_seconds: float,
    interval_seconds: float,
) -> int:
    """Expose client/server progress without changing the stock client's timing."""
    if timeout_seconds <= 0 or interval_seconds <= 0:
        raise ValueError("Client timeout and progress interval must be positive")
    started = time.monotonic()
    deadline = started + timeout_seconds
    offset = 0
    record_offset = 0
    record_counts = {"warmup": 0, "profiling": 0}
    with (output / "agentic-progress.jsonl").open("w") as observations:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout_seconds)
            try:
                status = process.wait(timeout=min(interval_seconds, remaining))
            except subprocess.TimeoutExpired:
                status = None
            record_offset, new_counts = audit_request_records(
                output / "agentx-artifacts/profile_export.jsonl",
                offset=record_offset,
                complete=status is not None,
            )
            for phase, count in new_counts.items():
                record_counts[phase] += count
            progress, offset = client_progress(
                output / "agentic-client.log", offset=offset, metrics_url=metrics_url
            )
            progress["client_elapsed_seconds"] = round(time.monotonic() - started, 3)
            progress["client_exit_code"] = status
            progress["successful_request_records"] = record_counts
            observations.write(json.dumps(progress) + "\n")
            observations.flush()
            tail = progress.pop("client_log_tail")
            print(f"AgentX progress: {json.dumps(progress)}", flush=True)
            if tail:
                print(tail, flush=True)
            if status is not None:
                return status


def client_environment(root: Path) -> dict[str, str]:
    """Keep client downloads separate from the read-only serving checkpoint."""
    return dict(
        os.environ,
        HF_HOME=str(root / "hf"),
        HF_HUB_CACHE=str(root / "hf/hub"),
        HF_DATASETS_CACHE=str(root / "hf/datasets"),
        AIPERF_DATASET_MMAP_CACHE_DIR=str(root / "dataset-mmap"),
        AIPERF_DATASET_MMAP_BASE_PATH=str(root / "mmap"),
        TOKENIZERS_PARALLELISM="false",
    )


def check_client_cache(output: Path) -> None:
    """Exercise the stock client's cache lock before allocating model GPUs."""
    from aiperf.common.environment import Environment
    from aiperf.dataset.mmap_cache import acquire_cache_lock, cache_dir

    if version("agentx-harness") != CLIENT_VERSION:
        raise ValueError("Unexpected AgentX client version")
    # Require explicit paths: the container user has no writable home directory.
    for name in ("AIPERF_DATASET_MMAP_CACHE_DIR", "AIPERF_DATASET_MMAP_BASE_PATH"):
        if not os.environ.get(name):
            raise ValueError(f"Missing writable client cache setting: {name}")
    paths = (cache_dir(), Path(Environment.DATASET.MMAP_BASE_PATH))
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path) as stream:
            stream.write(b"MiniMax AgentX cache preflight")
            stream.flush()

    async def check_lock():
        async with acquire_cache_lock("minimax-cache-preflight"):
            pass

    asyncio.run(check_lock())
    output.mkdir(parents=True, exist_ok=True)
    (output / "agentic-cache-preflight.json").write_text(
        json.dumps(
            {"passed": True, "cache_dir": str(paths[0]), "mmap_base": str(paths[1])},
            indent=2,
        )
        + "\n"
    )


def check_dataset_revision() -> str:
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(DATASET, revision="main").sha
    if revision != DATASET_REVISION:
        raise ValueError(f"Public dataset main changed: {revision}")
    return revision


def check_cached_revision() -> str:
    root = Path(os.environ["HF_HUB_CACHE"])
    revision = (
        (root / f"datasets--{DATASET.replace('/', '--')}" / "refs/main")
        .read_text()
        .strip()
    )
    if revision != DATASET_REVISION:
        raise ValueError(f"Cached public dataset main changed: {revision}")
    return revision


def prepare_dataset(output: Path) -> None:
    """Preload the stock HF loader and verify its exact source bytes."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    check_client_cache(output)
    if version("agentx-harness") != CLIENT_VERSION:
        raise ValueError("Unexpected AgentX client version")
    check_dataset_revision()
    source = Path(
        hf_hub_download(DATASET, "traces.jsonl", repo_type="dataset", revision="main")
    )
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(f"Trace corpus checksum mismatch: {digest}")
    dataset = load_dataset(
        DATASET, name=None, split="train", trust_remote_code=False, streaming=False
    )
    if len(dataset) != 393:
        raise ValueError(f"Expected all 393 traces, got {len(dataset)}")
    check_cached_revision()
    check_dataset_revision()
    (output / "agentic-dataset.json").write_text(
        json.dumps(
            {
                "client_version": CLIENT_VERSION,
                "dataset": DATASET,
                "public_dataset_alias": DATASET_ALIAS,
                "revision": DATASET_REVISION,
                "sha256": digest,
                "source_bytes": source.stat().st_size,
                "trace_count": len(dataset),
                "fingerprint": dataset._fingerprint,
                "cache_files": dataset.cache_files,
            },
            indent=2,
        )
        + "\n"
    )


def client_command(
    base: str, output: Path, model_path: Path, *, client: Path, concurrency: int
) -> list[str]:
    """Preserve trace delays and the full corpus at the requested concurrency."""
    if concurrency not in (16, 32, 64):
        raise ValueError("AgentX concurrency must be 16, 32 or 64")
    return [
        str(client),
        "profile",
        "--url",
        base,
        "--model",
        "minimax-m3.1-flash",
        "--tokenizer",
        str(model_path),
        "--concurrency",
        str(concurrency),
        "--benchmark-duration",
        str(DURATION_SECONDS),
        "--tokenizer-trust-remote-code",
        "--server-metrics",
        "http://127.0.0.1:8081/metrics",
        "--output-artifact-dir",
        str(output / "agentx-artifacts"),
        "--public-dataset",
        DATASET_ALIAS,
    ]


def metric_average(report: dict, key: str) -> float:
    value = float(report[key]["avg"])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {key}: {value}")
    return value


def summarize_report(
    report: dict, *, tp: int, requested_seconds: int, concurrency: int
) -> dict:
    """Retain raw statistics and flag partial or errored measurements."""
    if report["schema_version"] != "1.4":
        raise ValueError("Unreviewed AgentX export schema")
    factors = {"ns": 1e-9, "us": 1e-6, "ms": 1e-3, "s": 1.0, "sec": 1.0}
    duration = (
        metric_average(report, "benchmark_duration")
        * factors[report["benchmark_duration"]["unit"]]
    )
    throughput = metric_average(report, "output_token_throughput")
    if report["output_token_throughput"]["unit"] != "tokens/sec":
        raise ValueError("Unexpected throughput unit")
    requests = metric_average(report, "request_count")
    # AgentX emits ERROR_ONLY counters only when a matching error occurred.
    errors = (
        metric_average(report, "error_request_count")
        if "error_request_count" in report
        else 0
    )
    overflows = (
        metric_average(report, "context_overflow_count")
        if "context_overflow_count" in report
        else 0
    )
    metadata = report["metadata"]
    if (
        metadata["scenario"] != "agentx"
        or metadata["dataset"]["loader"] != DATASET_ALIAS
    ):
        raise ValueError("Report does not describe the requested AgentX dataset")
    coverage = metadata["metric_duration_coverage"]
    coverage_ok = bool(coverage) and all(
        row["expected_duration_seconds"] == requested_seconds
        and max(row["ttft_ratio"], row["inter_token_latency_ratio"]) >= 0.95
        for row in coverage
    )
    if tp not in (4, 8) or requests != int(requests) or errors != int(errors):
        raise ValueError("Invalid GPU or request count")
    return {
        "scope": "AgentX 1.0.14 full public trace replay with recorded worker cache initialization repair; inspect precision, cache and speculative acceptance before comparing servers",
        "tp": tp,
        "concurrency": concurrency,
        "requested_seconds": requested_seconds,
        "measured_seconds": duration,
        "completed_requests": int(requests),
        "error_requests": int(errors),
        "context_overflows": overflows,
        "scenario_metadata": metadata,
        "was_cancelled": report["was_cancelled"],
        "output_tokens_per_second": throughput,
        "output_tokens_per_second_per_gpu": throughput / tp,
        "input_sequence_length": report["input_sequence_length"],
        "output_sequence_length": report["output_sequence_length"],
        "time_to_first_token": report["time_to_first_token"],
        "request_latency": report["request_latency"],
        "matches_sa_concurrency": concurrency == 64,
        "inter_token_latency": report["inter_token_latency"],
        # The exported window is measured, not the configured timer. Retain
        # both; reject an early exit without requiring equality to the timer.
        "complete": duration >= requested_seconds * 0.99
        and report["was_cancelled"] is False
        and requests > 0,
        "passed": duration >= requested_seconds * 0.99
        and report["was_cancelled"] is False
        and requests > 0
        and errors == 0
        and overflows == 0
        and throughput > 0
        and coverage_ok
        and metadata["submission_valid"] is True,
    }


def run_agentic(
    base: str, output: Path, model_path: Path, *, tp: int, concurrency: int
) -> None:
    environment = client_environment(CLIENT_ROOT)
    python = str(CLIENT_ROOT / "client/bin/python")
    subprocess.run(
        [
            python,
            "-m",
            "test.ci_system.minimax_amd_agentx",
            "--check-revision",
        ],
        env=environment,
        check=True,
        timeout=120,
    )
    command = client_command(
        base,
        output,
        model_path,
        client=CLIENT_ROOT / "client/bin/agentx",
        concurrency=concurrency,
    )
    tokenizer_hashes = {}
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        tokenizer_hashes[name] = hashlib.sha256(
            (model_path / name).read_bytes()
        ).hexdigest()
    (output / "agentic-command.json").write_text(
        json.dumps(
            {
                "command": command,
                "client_version": CLIENT_VERSION,
                "tokenizer_sha256": tokenizer_hashes,
                "concurrency": concurrency,
                "benchmark_duration_seconds": DURATION_SECONDS,
                "dataset_revision": DATASET_REVISION,
            },
            indent=2,
        )
        + "\n"
    )
    with (output / "agentic-client.log").open("w") as log:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            status = wait_for_client(
                process,
                output,
                metrics_url="http://127.0.0.1:8081/metrics",
                timeout_seconds=9000,
                interval_seconds=30,
            )
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
    subprocess.run(
        [
            python,
            "-m",
            "test.ci_system.minimax_amd_agentx",
            "--check-revision",
        ],
        env=environment,
        check=True,
        timeout=120,
    )
    reports = list((output / "agentx-artifacts").rglob("profile_export_aiperf.json"))
    if len(reports) != 1:
        (output / "agentic-client-status.json").write_text(
            json.dumps(
                {"client_exit_code": status, "reports": len(reports), "passed": False},
                indent=2,
            )
            + "\n"
        )
        print((output / "agentic-client.log").read_text()[-12000:], flush=True)
        raise ValueError(
            f"AgentX exited {status}; expected one report, got {len(reports)}"
        )
    summary = summarize_report(
        json.loads(reports[0].read_text()),
        tp=tp,
        requested_seconds=DURATION_SECONDS,
        concurrency=concurrency,
    )
    summary["client_exit_code"] = status
    summary["passed"] = summary["passed"] and status == 0
    (output / "agentic-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if not summary["passed"]:
        raise ValueError(
            "AgentX run incomplete or contains errors; inspect raw artifacts"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--check-client-cache", action="store_true")
    modes.add_argument("--check-revision", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check_client_cache:
        if args.output is None:
            parser.error("--check-client-cache requires --output")
        check_client_cache(args.output)
    elif args.prepare:
        if args.output is None:
            parser.error("--prepare requires --output")
        prepare_dataset(args.output)
    else:
        check_dataset_revision()
        check_cached_revision()


if __name__ == "__main__":
    main()
