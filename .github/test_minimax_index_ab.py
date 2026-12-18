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

"""Check matched A/B accounting without a GPU."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "minimax_ab", Path(__file__).with_name("minimax-index-ab.py")
)
perf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf)


def test_summary_uses_wall_time_and_actual_cache_hits():
    rows = [
        {
            "usage": {
                "prompt_tokens": 8192,
                "completion_tokens": 1024,
                "prompt_tokens_details": {"cached_tokens": cached},
            },
            "ttft_s": 0.1,
            "tpot_s": 0.01,
        }
        for cached in (5632, 5632, 5760, 5760)
    ]
    result = perf.summarize(rows, 10)
    assert result["output_tokens_per_second"] == 409.6
    assert result["output_tokens_per_second_per_gpu"] == 102.4
    assert result["input_tokens_per_second"] == 3276.8
    assert result["prefix_cache_hit_percent"] == pytest.approx(69.53125)
    assert result["mean_ttft_ms"] == 100
    assert result["mean_tpot_ms"] == 10


@pytest.mark.parametrize("rows,elapsed", [([], 1), ([{}], 0), ([{}], -1)])
def test_summary_rejects_invalid_measurements(rows, elapsed):
    with pytest.raises(ValueError):
        perf.summarize(rows, elapsed)


def test_server_treatments_only_change_index_precision():
    baseline = perf.server_command("bfloat16", steps=7)
    field = baseline.index("--msa-index-cache-dtype") + 1
    for precision in ("nvfp4", "mxfp4"):
        candidate = perf.server_command(precision, steps=7)
        assert candidate[field] == precision
        candidate[field] = "bfloat16"
        assert candidate == baseline
