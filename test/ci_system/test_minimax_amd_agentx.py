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
from test.ci_system.minimax_amd_agentx import client_environment, summarize_report

import pytest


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
        "inter_token_latency": {"unit": "ms", "avg": 20},
    }


@pytest.mark.parametrize(
    "unit,scale", [("ns", 1e9), ("us", 1e6), ("ms", 1e3), ("s", 1), ("sec", 1)]
)
def test_duration_units_and_per_gpu_rate(unit, scale):
    source = report()
    source["benchmark_duration"] = {"unit": unit, "avg": 3600 * scale}
    summary = summarize_report(source, tp=4, requested_seconds=3600)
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
    summary = summarize_report(source, tp=4, requested_seconds=3600)
    assert not summary["passed"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1])
def test_invalid_throughput_fails(value):
    source = report()
    source["output_token_throughput"]["avg"] = value
    with pytest.raises(ValueError, match="Invalid"):
        summarize_report(source, tp=4, requested_seconds=3600)


def test_unknown_units_cannot_be_misreported():
    source = report()
    source["output_token_throughput"]["unit"] = "tokens/ms"
    with pytest.raises(ValueError, match="unit"):
        summarize_report(source, tp=4, requested_seconds=3600)


def test_clean_report_may_omit_error_only_counter():
    source = report()
    del source["error_request_count"]
    assert summarize_report(source, tp=4, requested_seconds=3600)["passed"]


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
    assert not summarize_report(source, tp=4, requested_seconds=3600)["passed"]
