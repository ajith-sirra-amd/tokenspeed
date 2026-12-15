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

"""All experimental quantization tiles preserve the existing UE8M0 contract."""

import pytest
import torch
from tokenspeed_kernel.ops.quantization import quantize_fp8
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.quantization import (  # isort: skip
    gluon_quantize_fp8_group32_ue8m0_gfx950 as kernel,
)

CONFIGS = [(16, 1), (32, 1), (32, 2), (64, 2), (64, 4), (128, 4), (256, 4)]


def launch(x, q, scales, config):
    tile, warps = config
    groups = x.numel() // 32
    kernel[((groups + tile - 1) // tile,)](
        x,
        q,
        scales,
        groups,
        K=x.shape[1],
        X_STRIDE=x.stride(0),
        GROUPS_PER_CTA=tile,
        NUM_WARPS=warps,
        num_warps=warps,
    )


def reference(x):
    return quantize_fp8(
        x,
        granularity="token_group",
        group_size=32,
        scale_encoding="ue8m0",
        enable_pdl=False,
        override="triton_quantize_fp8_group32_ue8m0",
        solution=None,
    )


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "rows,k,padding",
    [
        (1, 96, 0),
        (7, 768, 32),
        (32, 6144, 0),
        (64, 2048, 0),
        (129, 6144, 32),
        (641, 5120, 0),
    ],
)
def test_tiles_exact_values_and_guard_rows(config, dtype, rows, k, padding):
    torch.manual_seed(rows * k)
    x = (
        torch.randn(rows, k + padding, device="cuda")
        * torch.logspace(-10, 10, k + padding, device="cuda")
    ).to(dtype)[:, :k]
    x[0, :32] = 0
    x[0, 32:64] = 1e-30
    x[0, 64:96] = 56
    codes = torch.full((rows + 2, k), 71, dtype=torch.uint8, device="cuda")
    scales = torch.full((rows + 2, k // 32), 71, dtype=torch.uint8, device="cuda")
    launch(x, codes[1:-1].view(torch.float8_e4m3fn), scales[1:-1], config)
    qref, sref = reference(x)
    assert torch.equal(codes[1:-1], qref.view(torch.uint8))
    assert torch.equal(scales[1:-1], sref)
    assert (codes[[0, -1]] == 71).all()
    assert (scales[[0, -1]] == 71).all()


@pytest.mark.parametrize("config", CONFIGS)
def test_tiles_read_changed_inputs_on_graph_replay(config):
    x = torch.randn(7, 768, device="cuda", dtype=torch.bfloat16)
    q, scales = reference(x)
    launch(x, q, scales, config)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(x, q, scales, config)
    for factor in (0.01, 1000, 0):
        x.mul_(factor)
        graph.replay()
        qref, sref = reference(x)
        assert torch.equal(q.view(torch.uint8), qref.view(torch.uint8))
        assert torch.equal(scales, sref)


@pytest.mark.parametrize("config", CONFIGS)
def test_tiles_no_recompile_as_batch_changes(config):
    x = torch.randn(300, 6144, device="cuda", dtype=torch.bfloat16)
    q, scales = reference(x)
    launch(x[:1], q[:1], scales[:1], config)
    with assert_no_triton_compile(kernel):
        for rows in (2, 6, 16, 32, 64, 128, 192, 300):
            launch(x[:rows], q[:rows], scales[:rows], config)
    qref, sref = reference(x)
    assert torch.equal(q.view(torch.uint8), qref.view(torch.uint8))
    assert torch.equal(scales, sref)
