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

"""Reject incomplete AgentX measurements and respect exported metric units."""

import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from test.ci_system.minimax_amd_agentx import (
    audit_request_records,
    client_environment,
    client_progress,
    summarize_report,
    wait_for_client,
)
from threading import Thread

import pytest


def record(phase="warmup"):
    return {
        "metadata": {
            "benchmark_phase": phase,
            "was_cancelled": False,
            "context_overflow_skip": False,
            "x_request_id": "test-request",
        },
        "metrics": {"usage_completion_tokens": {"value": 1, "unit": "tokens"}},
    }


def test_record_reader_waits_for_partial_writes_and_counts_phases(tmp_path):
    path = tmp_path / "records.jsonl"
    assert audit_request_records(path, offset=0, complete=False) == (
        0,
        {"warmup": 0, "profiling": 0},
    )
    first = json.dumps(record()) + "\n"
    second = json.dumps(record("profiling")) + "\n"
    path.write_text(first + second[:20])
    offset, counts = audit_request_records(path, offset=0, complete=False)
    assert offset == len(first)
    assert counts == {"warmup": 1, "profiling": 0}
    with path.open("a") as stream:
        stream.write(second[20:])
    end, counts = audit_request_records(path, offset=offset, complete=True)
    assert end == path.stat().st_size
    assert counts == {"warmup": 0, "profiling": 1}


@pytest.mark.parametrize("phase", ["warmup", "profiling"])
@pytest.mark.parametrize("failure", ["error", "was_cancelled", "context_overflow_skip"])
def test_failed_request_cannot_pass_even_during_warmup(tmp_path, phase, failure):
    row = record(phase)
    if failure == "error":
        row["metrics"] = {}
        row["error"] = {"type": "InvalidInferenceResultError", "message": "No content"}
    else:
        row["metadata"][failure] = True
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match=f"{phase} request failed"):
        audit_request_records(path, offset=0, complete=False)


@pytest.mark.parametrize("failure", ["missing", "partial", "truncated"])
def test_incomplete_final_request_evidence_fails(tmp_path, failure):
    path = tmp_path / "records.jsonl"
    offset = 0
    if failure == "partial":
        path.write_text(json.dumps(record()))
    elif failure == "truncated":
        path.write_text("")
        offset = 10
    with pytest.raises(ValueError):
        audit_request_records(path, offset=offset, complete=True)


@pytest.fixture
def metrics_server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/missing":
                self.send_error(503)
                return
            data = (
                "# HELP tokenspeed:completion_tokens_total Output tokens\n"
                'tokenspeed:completion_tokens_total{dp_rank="0"} 1234\n'
                'tokenspeed:num_requests_running{dp_rank="0"} 17\n'
                "tokenspeed:num_requests_inflight 21\n"
                "unrelated_metric 999\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_progress_reports_new_client_bytes_and_server_counters(
    tmp_path, metrics_server
):
    path = tmp_path / "client.log"
    path.write_text("WARMUP cache pressure\n")
    progress, offset = client_progress(path, offset=0, metrics_url=metrics_server)
    assert progress["client_log_tail"] == "WARMUP cache pressure\n"
    assert progress["server_metrics"] == [
        'tokenspeed:completion_tokens_total{dp_rank="0"} 1234',
        'tokenspeed:num_requests_running{dp_rank="0"} 17',
        "tokenspeed:num_requests_inflight 21",
    ]
    with path.open("a") as stream:
        stream.write("PROFILING started\n")
    progress, offset = client_progress(path, offset=offset, metrics_url=metrics_server)
    assert progress["client_log_tail"] == "PROFILING started\n"
    assert progress["omitted_log_bytes"] == 0
    assert offset == path.stat().st_size


def test_progress_bounds_output_without_truncating_source(tmp_path, metrics_server):
    path = tmp_path / "client.log"
    path.write_bytes(b"x" * 20000 + b"\nlast line\n")
    progress, offset = client_progress(path, offset=0, metrics_url=metrics_server)
    assert len(progress["client_log_tail"]) == 16384
    assert progress["client_log_tail"].endswith("last line\n")
    assert progress["omitted_log_bytes"] == path.stat().st_size - 16384
    assert path.stat().st_size == 20011
    progress, _ = client_progress(path, offset=offset, metrics_url=metrics_server)
    assert progress["client_log_tail"] == ""


@pytest.mark.parametrize("exit_code", [0, 7])
def test_wait_reports_live_progress_and_preserves_exit_code(
    tmp_path, metrics_server, exit_code, capsys
):
    artifact = tmp_path / "agentx-artifacts"
    artifact.mkdir()
    (artifact / "profile_export.jsonl").write_text(json.dumps(record()) + "\n")
    with (tmp_path / "agentic-client.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                f"import time; print('WARMUP'); time.sleep(0.15); print('DONE'); raise SystemExit({exit_code})",
            ],
            stdout=log,
        )
        try:
            status = wait_for_client(
                process,
                tmp_path,
                metrics_url=metrics_server,
                timeout_seconds=5,
                interval_seconds=0.03,
            )
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
    assert status == exit_code
    observations = [
        json.loads(line)
        for line in (tmp_path / "agentic-progress.jsonl").read_text().splitlines()
    ]
    assert any(row["client_exit_code"] is None for row in observations)
    assert observations[-1]["client_exit_code"] == exit_code
    assert "WARMUP" in capsys.readouterr().out
    assert "DONE" in "".join(row["client_log_tail"] for row in observations)


def test_wait_rejects_failed_records_before_client_exits(tmp_path, metrics_server):
    artifact = tmp_path / "agentx-artifacts"
    artifact.mkdir()
    row = record()
    row["error"] = {"type": "InvalidInferenceResultError", "message": "No content"}
    (artifact / "profile_export.jsonl").write_text(json.dumps(row) + "\n")
    with (tmp_path / "agentic-client.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"], stdout=log
        )
        try:
            with pytest.raises(ValueError, match="warmup request failed"):
                wait_for_client(
                    process,
                    tmp_path,
                    metrics_url=metrics_server,
                    timeout_seconds=5,
                    interval_seconds=0.03,
                )
            assert process.poll() is None
        finally:
            process.kill()
            process.wait()


def test_wait_timeout_preserves_progress_and_unavailable_metrics(
    tmp_path, metrics_server
):
    with (tmp_path / "agentic-client.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-c", "import time; time.sleep(30)"], stdout=log
        )
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                wait_for_client(
                    process,
                    tmp_path,
                    metrics_url=f"{metrics_server}/missing",
                    timeout_seconds=0.15,
                    interval_seconds=0.03,
                )
        finally:
            process.kill()
            process.wait()
    observations = [
        json.loads(line)
        for line in (tmp_path / "agentic-progress.jsonl").read_text().splitlines()
    ]
    assert observations
    assert all("503" in row["metrics_error"] for row in observations)
    assert all("server_metrics" not in row for row in observations)


def test_stock_client_cache_preflight(tmp_path):
    pytest.importorskip("aiperf")
    output = tmp_path / "results"
    command = [
        sys.executable,
        "-m",
        "test.ci_system.minimax_amd_agentx",
        "--check-client-cache",
        "--output",
        str(output),
    ]
    env = client_environment(tmp_path)
    subprocess.run(command, env=env, check=True, capture_output=True, text=True)
    result = json.loads((output / "agentic-cache-preflight.json").read_text())
    assert result["passed"]
    assert result["cache_dir"] == str(tmp_path / "dataset-mmap")
    assert result["mmap_base"] == str(tmp_path / "mmap")
    assert (tmp_path / "dataset-mmap/minimax-cache-preflight.lock").is_file()

    # A missing setting must fail before accepting an unwritable default cache.
    del env["AIPERF_DATASET_MMAP_CACHE_DIR"]
    failure = subprocess.run(command, env=env, capture_output=True, text=True)
    assert failure.returncode != 0
    assert "Missing writable client cache setting" in failure.stderr


def report():
    return {
        "schema_version": "1.4",
        "metadata": {
            "scenario": "agentx",
            "submission_valid": True,
            "dataset": {"loader": "semianalysis_cc_traces_weka_062126"},
            "metric_duration_coverage": [
                {
                    "expected_duration_seconds": 3600,
                    "ttft_ratio": 0.99,
                    "inter_token_latency_ratio": 1.0,
                }
            ],
        },
        "was_cancelled": False,
        "benchmark_duration": {"unit": "ns", "avg": 3600e9},
        "output_token_throughput": {"unit": "tokens/sec", "avg": 3200},
        "request_count": {"unit": "requests", "avg": 11000},
        "error_request_count": {"unit": "requests", "avg": 0},
        "input_sequence_length": {"unit": "tokens", "avg": 140000},
        "output_sequence_length": {"unit": "tokens", "avg": 1000},
        "time_to_first_token": {"unit": "ms", "avg": 500},
        "request_latency": {"unit": "ms", "avg": 7000},
        "inter_token_latency": {"unit": "ms", "avg": 20},
    }


@pytest.mark.parametrize(
    "unit,scale", [("ns", 1e9), ("us", 1e6), ("ms", 1e3), ("s", 1), ("sec", 1)]
)
def test_duration_units_and_per_gpu_rate(unit, scale):
    source = report()
    source["benchmark_duration"] = {"unit": unit, "avg": 3600 * scale}
    summary = summarize_report(source, tp=4, requested_seconds=3600, concurrency=64)
    assert summary["passed"]
    assert summary["measured_seconds"] == pytest.approx(3600)
    assert summary["output_tokens_per_second_per_gpu"] == 800
    assert summary["input_sequence_length"] == source["input_sequence_length"]


@pytest.mark.parametrize(
    "failure", ["cancelled", "early_exit", "no_requests", "errors", "zero_throughput"]
)
def test_bad_benchmarks_cannot_pass(failure):
    source = report()
    if failure == "cancelled":
        source["was_cancelled"] = True
    elif failure == "early_exit":
        source["benchmark_duration"]["avg"] = 300e9
    elif failure == "no_requests":
        source["request_count"]["avg"] = 0
    elif failure == "errors":
        source["error_request_count"]["avg"] = 1
    else:
        source["output_token_throughput"]["avg"] = 0
    summary = summarize_report(source, tp=4, requested_seconds=3600, concurrency=64)
    assert not summary["passed"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_throughput_fails(value):
    source = report()
    source["output_token_throughput"]["avg"] = value
    with pytest.raises(ValueError, match="Invalid"):
        summarize_report(source, tp=4, requested_seconds=3600, concurrency=64)


def test_unknown_units_cannot_be_misreported():
    source = report()
    source["output_token_throughput"]["unit"] = "tokens/ms"
    with pytest.raises(ValueError, match="unit"):
        summarize_report(source, tp=4, requested_seconds=3600, concurrency=64)


def test_clean_report_may_omit_error_only_counter():
    source = report()
    del source["error_request_count"]
    assert summarize_report(source, tp=4, requested_seconds=3600, concurrency=64)[
        "passed"
    ]


@pytest.mark.parametrize("failure", ["coverage", "scenario", "overflow"])
def test_invalid_scenario_cannot_pass(failure):
    source = report()
    if failure == "coverage":
        row = source["metadata"]["metric_duration_coverage"][0]
        row["ttft_ratio"] = row["inter_token_latency_ratio"] = 0.5
    elif failure == "scenario":
        source["metadata"]["submission_valid"] = False
    else:
        source["context_overflow_count"] = {"unit": "requests", "avg": 1}
    assert not summarize_report(source, tp=4, requested_seconds=3600, concurrency=64)[
        "passed"
    ]


@pytest.mark.parametrize("concurrency", [16, 32, 64])
def test_report_retains_latency_and_comparison_scope(concurrency):
    source = report()
    summary = summarize_report(
        source, tp=4, requested_seconds=3600, concurrency=concurrency
    )
    assert summary["passed"]
    assert summary["concurrency"] == concurrency
    assert summary["matches_sa_concurrency"] == (concurrency == 64)
    assert summary["request_latency"] == source["request_latency"]
