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

from __future__ import annotations

import copy
import math
from test.ci_system.minimax_amd_gemm_probe import (
    candidate_configs,
    projection_shapes,
    validate_report,
)

import pytest


def test_projection_geometry_accounts_for_tp8_kv_replication():
    assert projection_shapes(4) == {
        "qkv_index": (2560, 6144),
        "attention_output": (6144, 2048),
        "shared_gate_up": (1536, 6144),
        "shared_down": (6144, 768),
    }
    assert projection_shapes(8) == {
        "qkv_index": (1536, 6144),
        "attention_output": (6144, 1024),
        "shared_gate_up": (768, 6144),
        "shared_down": (6144, 384),
    }


@pytest.mark.parametrize("tp", [0, 2, 16])
def test_experiment_rejects_uncovered_partitions(tp):
    with pytest.raises(ValueError):
        projection_shapes(tp)


@pytest.mark.parametrize("m", [32, 64, 128, 256])
@pytest.mark.parametrize("k", [384, 768, 1024, 2048, 6144])
def test_candidates_preserve_baseline_and_kernel_pipeline_constraints(m, k):
    baseline = (32, 32, 128, 1, 2, 2, 1, 8)
    configs = candidate_configs(m, k, baseline)
    assert configs[0] == baseline
    assert len(configs) == len(set(configs))
    for _, _, bk, _, _, buffers, split, _ in configs:
        tiles = math.ceil(k / bk)
        assert tiles % split == 0
        assert tiles // split >= buffers - 1


def complete_report():
    report = {
        "passed": True,
        "source_sha": "expected",
        "tp": 4,
        "rows": [64, 128],
        "mode": "tune",
        "device": "AMD Instinct MI355X",
        "results": [],
    }
    for name, (n, k) in projection_shapes(4).items():
        for m in report["rows"]:
            weight_bytes = n * k + n * (k // 32)
            rotations = math.ceil(512 * 1024**2 / weight_bytes)
            configs = candidate_configs(m, k, (32, 32, 128, 1, 2, 2, 1, 8))
            report["results"].append(
                {
                    "projection": name,
                    "shape": [m, n, k],
                    "passed": True,
                    "rotations": rotations,
                    "weight_rotation_bytes": rotations * weight_bytes,
                    "candidates": [
                        {
                            "config": config,
                            "baseline": index == 0,
                            "passed": True,
                            "samples_us": [5.0, 6.0, 7.0, 8.0, 9.0],
                            "median_us": 7.0,
                        }
                        for index, config in enumerate(configs)
                    ],
                }
            )
    return report


def test_complete_probe_report():
    report = complete_report()
    assert (
        validate_report(report, source_sha="expected", tp=4, rows=[64, 128]) == report
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "sha",
        "device",
        "rows",
        "tp",
        "mode",
        "missing",
        "duplicate",
        "rotation",
        "failed",
        "missing_candidate",
        "baseline",
        "nan",
        "median",
        "samples",
    ],
)
def test_rejects_incomplete_or_invalid_probe_evidence(corruption):
    report = copy.deepcopy(complete_report())
    case = report["results"][0]
    candidate = case["candidates"][0]
    if corruption in ("device", "rows", "tp", "mode"):
        report[corruption] = "wrong"
    elif corruption == "sha":
        report["source_sha"] = "wrong"
    elif corruption == "missing":
        report["results"].pop()
    elif corruption == "duplicate":
        report["results"][-1] = copy.deepcopy(case)
    elif corruption == "rotation":
        case["weight_rotation_bytes"] = 1
    elif corruption == "failed":
        candidate["passed"] = False
    elif corruption == "missing_candidate":
        case["candidates"].pop()
    elif corruption == "baseline":
        candidate["baseline"] = False
    elif corruption == "nan":
        candidate["samples_us"][0] = float("nan")
    elif corruption == "median":
        candidate["median_us"] = 0.01
    elif corruption == "samples":
        candidate["samples_us"] = [7.0]
    with pytest.raises(ValueError):
        validate_report(report, source_sha="expected", tp=4, rows=[64, 128])
