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

import math
from test.ci_system.minimax_amd_gemm_probe import candidate_configs, projection_shapes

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


@pytest.mark.parametrize("m", [32, 64, 65, 96, 128, 256])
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
