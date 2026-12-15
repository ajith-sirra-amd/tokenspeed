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

"""Validate timing accounting for the four-rank decode diagnostic."""

from test.ci_system.minimax_amd_metadata_cache_serving_ab import (
    numa_page_counts,
    summarize_wave,
)

import pytest


def row(start, first, done):
    return {
        "started": start,
        "first_token": first,
        "completed": done,
        "response": {"usage": {"completion_tokens": 1024}},
    }


def test_wave_reports_overlap_and_accounts_for_all_request_time():
    report = summarize_wave(
        [row(1, 2, 7), row(1.5, 3, 8)], wave_start=0.5, all_ready=3.1
    )
    assert report["common_decode_tail_seconds"] == pytest.approx(4.9)
    assert report["wave_seconds"] == pytest.approx(7.5)
    assert report["fixed_wave_output_tokens_per_second"] == pytest.approx(2048 / 7.5)
    assert report["median_request_seconds"] == pytest.approx(6.25)


@pytest.mark.parametrize(
    "rows,ready",
    [([], 2), ([row(1, 2, 3)], 3.1), ([row(1, 3, 4)], 2), ([row(1, 1, 4)], 2)],
)
def test_invalid_or_nonoverlapping_windows_are_rejected(rows, ready):
    with pytest.raises(ValueError):
        summarize_wave(rows, wave_start=0.5, all_ready=ready)


def test_numa_page_counts_sum_only_node_fields():
    maps = "1000 default file=/model N0=5 N1=2 kernelpagesize_kB=4\n2000 bind:1 anon=7 N1=7\n"
    assert numa_page_counts(maps) == {"0": 5, "1": 9}
    assert numa_page_counts("") == {}
