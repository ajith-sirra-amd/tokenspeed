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

"""Artifact validation rejects gaps and invalid timing evidence before handoff."""

import copy
import math
from test.ci_system.minimax_amd_sparse_prefill_probe import case_specs, validate_report

import pytest


@pytest.mark.parametrize("fp8", [False, True])
def test_baseline_cache_formats_match_reference(fp8):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU is required for sparse-prefill kernels")
    from test.ci_system.minimax_amd_sparse_prefill_probe import (
        baseline,
        make_case,
        reference,
    )

    case = make_case((3,), (127,), fp8=fp8, seed=17)
    output = baseline(case)
    for token in range(3):
        torch.testing.assert_close(
            output[token].float(), reference(case, token), atol=0.01, rtol=0.01
        )


def complete_report():
    report = {
        "passed": True,
        "source_sha": "expected",
        "device": "AMD Instinct MI355X",
        "gqa_heads": 16,
        "checks": [],
        "timings": [],
    }
    for fp8 in (False, True):
        for name, lengths, prefixes in case_specs():
            row = {
                "name": name,
                "fp8": fp8,
                "lengths": lengths,
                "prefixes": prefixes,
                "passed": True,
                "candidates": [
                    {
                        "chunks": chunks,
                        "passed": True,
                        "max_abs_vs_baseline": 0.001,
                        "graph_input_updates": 2,
                        "empty_selected_zero": True,
                        "reference_tokens": [0],
                    }
                    for chunks in (1, 2, 4, 8)
                ],
            }
            report["checks"].append(row)
        for name, lengths, prefixes in case_specs()[2:]:
            row = {
                "name": name,
                "fp8": fp8,
                "lengths": lengths,
                "prefixes": prefixes,
                "passed": True,
                "rotation_count": 100,
                "rotation_bytes": 512 * 1024**2,
                "candidates": [
                    {
                        "chunks": chunks,
                        "passed": True,
                        "baseline_samples_us": [10.0] * 6,
                        "candidate_samples_us": [8.0] * 6,
                        "baseline_median_us": 10.0,
                        "candidate_median_us": 8.0,
                        "speedup": 1.25,
                    }
                    for chunks in (1, 2, 4, 8)
                ],
            }
            report["timings"].append(row)
    return report


def test_accepts_complete_reproducible_report():
    report = complete_report()
    assert validate_report(report, source_sha="expected") == report


@pytest.mark.parametrize(
    "corruption",
    [
        "source",
        "failure",
        "device",
        "coverage",
        "shape",
        "candidate",
        "graph",
        "empty",
        "nan",
        "samples",
        "median",
        "speedup",
        "rotation",
    ],
)
def test_rejects_invalid_evidence(corruption):
    report = copy.deepcopy(complete_report())
    row, timing = report["checks"][0], report["timings"][0]
    if corruption == "source":
        report["source_sha"] = "other"
    elif corruption == "failure":
        report["passed"] = False
    elif corruption == "device":
        report["device"] = "AMD Instinct MI350X"
    elif corruption == "coverage":
        report["checks"].pop()
    elif corruption == "shape":
        row["prefixes"] = [500]
    elif corruption == "candidate":
        row["candidates"].pop()
    elif corruption == "graph":
        row["candidates"][0]["graph_input_updates"] = 0
    elif corruption == "empty":
        row["candidates"][0]["empty_selected_zero"] = False
    elif corruption == "nan":
        timing["candidates"][0]["baseline_samples_us"][0] = math.nan
    elif corruption == "samples":
        timing["candidates"][0]["candidate_samples_us"].pop()
    elif corruption == "median":
        timing["candidates"][0]["candidate_median_us"] = 1.0
    elif corruption == "speedup":
        timing["candidates"][0]["speedup"] = 2.0
    elif corruption == "rotation":
        timing["rotation_bytes"] = 128
    with pytest.raises(ValueError):
        validate_report(report, source_sha="expected")
