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

import pytest
import torch
from tokenspeed_kernel.numerics.torch.gemm import torch_mm_fp8_blockscale
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 MXFP8 decode GEMM tests",
        allow_module_level=True,
    )

from tokenspeed_kernel.workspace import capture_session, zeroed_state  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (  # noqa: E402
    gluon_mm_mxfp8_decode_gfx950,
    gluon_mm_mxfp8_decode_num_counters_gfx950,
    launch_gluon_mm_mxfp8_decode_gfx950,
)

# Inputs dequantize exactly and both sides accumulate in FP32 before one BF16
# rounding, so outputs differ by at most one BF16 ULP (2**-8 relative) plus
# FP32 accumulation-order noise on near-zero outputs.
_ATOL = 1e-3
_RTOL = 2**-8
_MINIMAX_SHAPES = [(2560, 6144), (6144, 2048), (1536, 6144), (6144, 768)]


def _operands(m: int, n: int, k: int):
    a = (torch.randn((m, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda") * 0.5).to(torch.float8_e4m3fn)
    a_scales = torch.randint(120, 130, (m, k // 32), device="cuda", dtype=torch.uint8)
    b_scales = torch.randint(118, 128, (n, k // 32), device="cuda", dtype=torch.uint8)
    return a, b, a_scales, b_scales


def _reference(a, b, a_scales, b_scales) -> torch.Tensor:
    return torch_mm_fp8_blockscale(
        a, b, a_scales, b_scales, torch.float32, block_size=[1, 32]
    )


def _run(a, b, a_scales, b_scales, out=None) -> torch.Tensor:
    counters = zeroed_state(
        gluon_mm_mxfp8_decode_num_counters_gfx950(
            a.shape[0], b.shape[0], a.shape[1], fp32_scales=False
        ),
        dtype=torch.int32,
        device=a.device,
    )
    return launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        b,
        a_scales,
        b_scales,
        torch.bfloat16,
        alpha=None,
        block_size=[1, 32],
        counters=counters,
        out=out,
    )


@pytest.mark.parametrize(
    "m,n,k",
    [
        # DeepSeek V4.1 TP4 decode projections across the M buckets.
        (1, 8192, 1280),
        (6, 5120, 2048),
        (24, 1152, 5120),
        (48, 1792, 5120),
        (96, 5120, 576),
        (192, 8192, 1280),
        (256, 1536, 5120),
        # Ragged N and a K that is not a multiple of the K tile.
        (37, 1000, 800),
    ],
)
def test_matches_dequantized_reference(m: int, n: int, k: int) -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    actual = _run(a, b, a_scales, b_scales)
    torch.testing.assert_close(
        actual.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )


def test_writes_strided_out_deterministically() -> None:
    torch.manual_seed(0)
    m, n, k = 6, 1152, 5120  # split-K route
    a, b, a_scales, b_scales = _operands(m, n, k)
    backing = torch.empty((m, n + 24), device="cuda", dtype=torch.bfloat16)
    out = backing[:, :n]
    actual = _run(a, b, a_scales, b_scales, out=out)
    assert actual is out
    torch.testing.assert_close(
        out.float(), _reference(a, b, a_scales, b_scales), atol=_ATOL, rtol=_RTOL
    )
    # The split-K reduction sums partials in split order.
    for _ in range(3):
        assert torch.equal(_run(a, b, a_scales, b_scales), actual)


@pytest.mark.parametrize("n,k", [(1792, 5120), *_MINIMAX_SHAPES])
def test_row_count_does_not_recompile(n: int, k: int) -> None:
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(256, n, k)
    expected = _reference(a, b, a_scales, b_scales)

    def run(rows: int) -> torch.Tensor:
        return _run(a[:rows], b, a_scales[:rows], b_scales)

    # One row count per M bucket compiles each tile configuration.
    for rows in (1, 32, 33, 128, 129):
        run(rows)
    with assert_no_triton_compile(gluon_mm_mxfp8_decode_gfx950):
        for rows in (2, 5, 6, 10, 12, 17, 20, 24, 40, 48, 80, 96, 120, 144, 186, 192):
            # Rows are independent: a shorter batch is a prefix.
            torch.testing.assert_close(
                run(rows).float(), expected[:rows], atol=_ATOL, rtol=_RTOL
            )


@pytest.mark.parametrize(
    "m,n,k",
    [(12, 1152, 5120)]
    + [(m, n, k) for n, k in _MINIMAX_SHAPES for m in (24, 33, 64, 65, 128, 192)],
)
def test_hip_graph_replay_keeps_counters_zeroed(m: int, n: int, k: int) -> None:
    # A captured split-K launch gets counters zeroed outside the graph; every
    # replay leaves them zeroed for the next.
    torch.manual_seed(0)
    a, b, a_scales, b_scales = _operands(m, n, k)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        _run(a, b, a_scales, b_scales, out=out)
        with capture_session(graph), torch.cuda.graph(graph, stream=stream):
            _run(a, b, a_scales, b_scales, out=out)
    stream.synchronize()

    for _ in range(3):
        new_a, _, new_scales, _ = _operands(m, n, k)
        a.copy_(new_a)
        a_scales.copy_(new_scales)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out.float(),
            _reference(a, b, a_scales, b_scales),
            atol=_ATOL,
            rtol=_RTOL,
        )


@pytest.mark.parametrize("n,k", _MINIMAX_SHAPES)
@pytest.mark.parametrize("m", [16, 17, 24, 32, 33, 64, 65, 96, 128, 129, 192, 256])
def test_minimax_bucket_boundaries(m: int, n: int, k: int) -> None:
    torch.manual_seed(21)
    operands = _operands(m, n, k)
    torch.testing.assert_close(
        _run(*operands).float(), _reference(*operands), atol=_ATOL, rtol=_RTOL
    )


@pytest.mark.parametrize("n,k", _MINIMAX_SHAPES)
@pytest.mark.parametrize("m", [65, 128])
def test_minimax_small_residual_after_cancellation(m: int, n: int, k: int) -> None:
    # Each group sums 448 + 1/16 - 448. Retain the small residual even
    # when the larger terms cancel; do not weaken the exact-upcast contract.
    a = torch.ones((m, k), device="cuda", dtype=torch.float8_e4m3fn)
    values = torch.zeros((n, k), device="cuda")
    values[:, 0::32] = 448
    values[:, 1::32] = 0.0625
    values[:, 2::32] = -448
    b = values.to(a.dtype)
    sa = torch.full((m, k // 32), 127, device="cuda", dtype=torch.uint8)
    sb = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
    expected = torch.full((m, n), (k // 32) / 16, device="cuda")
    torch.testing.assert_close(_run(a, b, sa, sb).float(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("n,k", _MINIMAX_SHAPES)
@pytest.mark.parametrize("m", [24, 128, 192])
def test_minimax_fp32_scale_contract(m: int, n: int, k: int) -> None:
    # The native-scale tuning must still leave arbitrary (not power-of-two)
    # K128 coefficients in FP32, including the shapes sharing the native table.
    torch.manual_seed(22)
    a, b, _, _ = _operands(m, n, k)
    sa = torch.rand((m, k // 128), device="cuda") * 0.1 + 0.01
    sb = torch.rand(((n + 127) // 128, k // 128), device="cuda") * 0.1 + 0.01
    counters = zeroed_state(
        gluon_mm_mxfp8_decode_num_counters_gfx950(m, n, k, fp32_scales=True),
        dtype=torch.int32,
        device=a.device,
    )
    actual = launch_gluon_mm_mxfp8_decode_gfx950(
        a,
        b,
        sa,
        sb,
        torch.bfloat16,
        alpha=None,
        block_size=[128, 128],
        counters=counters,
        out=None,
    )
    left = a.double() * sa.double().repeat_interleave(128, 1)
    right = b.double() * sb.double().repeat_interleave(128, 0)[:n].repeat_interleave(
        128, 1
    )
    exact = left @ right.T
    magnitude = left.abs() @ right.abs().T
    # BF16 output rounding plus FP8 MFMA internal accumulation precision.
    bound = 2**-8 * exact.abs() + 2**-16 * magnitude
    assert bool(((actual.double() - exact).abs() <= bound).all())
    assert torch.count_nonzero(counters).item() == 0


def _check_minimax_release_resume() -> None:
    import gc

    from tokenspeed_kernel.workspace import set_zeroed_state_region
    from tokenspeed_kernel_amd._scratch import set_scratch_region
    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()

    def region():
        return saver.region(tag="weights", enable_cpu_backup=True)

    set_zeroed_state_region(region)
    set_scratch_region(region)
    # Increasing M grows the split partials and arrival state. A later smaller
    # call also exercises buffers retained by earlier launches.
    for m in (17, 33, 64, 65, 128, 129, 256, 96, 48, 24):
        with region():
            operands = _operands(m, 2560, 6144)
            out = torch.empty((m, 2560), device="cuda", dtype=torch.bfloat16)
        pointers = [tensor.data_ptr() for tensor in operands]
        snapshots = [tensor.cpu() for tensor in operands]
        # Keep reference BLAS work off the GPU: its retained workspace would
        # pollute the ordinary-allocator check for the kernel under test.
        expected = _reference(*snapshots)
        _run(*operands, out=out)
        for _ in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume(tag="weights")
            for tensor, pointer, snapshot in zip(operands, pointers, snapshots):
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(
                    tensor.cpu().float(), snapshot.float(), rtol=0, atol=0
                )
            _run(*operands, out=out)
            torch.testing.assert_close(
                out.cpu().float(), expected, atol=_ATOL, rtol=_RTOL
            )


def test_minimax_release_resume() -> None:
    import subprocess
    import sys
    from pathlib import Path

    torch_memory_saver = pytest.importorskip("torch_memory_saver")

    source = (
        "import sys, runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[4])!r}); "
        f"runpy.run_path({__file__!r})['_check_minimax_release_resume']()"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=600)
