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

"""Validate paired index-probe timing summaries."""

from __future__ import annotations

from test.ci_system.minimax_amd_fp4_index_probe import compare_samples

import pytest


def test_comparison_uses_medians_and_retains_rounds():
    a, b = [1.0, 100.0, 2.0], [4.0, 2.0, 200.0]
    result = compare_samples(a, b)
    assert result["bf16_median_ms"] == 2.0
    assert result["nvfp4_median_ms"] == 4.0
    assert result["latency_change_percent"] == 100.0
    assert result["bf16_ms"] == a and result["nvfp4_ms"] == b


@pytest.mark.parametrize(
    "a,b",
    [
        ([1.0, 2.0], [1.0, 2.0]),
        ([1.0, 2.0, 3.0], [1.0, 2.0]),
        ([1.0, 0.0, 2.0], [1.0, 2.0, 3.0]),
        ([1.0, float("nan"), 2.0], [1.0, 2.0, 3.0]),
        ([1.0, 2.0, 3.0], [1.0, 2.0, float("inf")]),
    ],
)
def test_comparison_rejects_invalid_evidence(a, b):
    with pytest.raises(ValueError):
        compare_samples(a, b)
