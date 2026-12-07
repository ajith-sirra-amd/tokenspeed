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

from test.ci_system.minimax_amd_agentic_paths import check_host_reuse

import pytest


def test_host_reuse_keeps_device_and_host_hits_separate():
    before = {"prompt": 100, "device_hit": 40, "host_hit": 20, "peer_hit": 0}
    after = {"prompt": 1100, "device_hit": 140, "host_hit": 820, "peer_hit": 0}
    assert check_host_reuse(before, after) == {
        "total_hit_percent": 90,
        "host_hit_percent": 80,
    }


@pytest.mark.parametrize(
    "prompt,device,host",
    [(1000, 999, 0), (1000, 100, 700), (1000, 0, 800), (0, 0, 0), (100, 30, 80)],
)
def test_false_host_reuse_or_invalid_counters_fail(prompt, device, host):
    before = {"prompt": 0, "device_hit": 0, "host_hit": 0, "peer_hit": 0}
    after = {"prompt": prompt, "device_hit": device, "host_hit": host, "peer_hit": 0}
    with pytest.raises(ValueError):
        check_host_reuse(before, after)
