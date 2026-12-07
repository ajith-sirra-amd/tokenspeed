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

"""Isolated native-NVFP4 arithmetic and lifecycle checks using upstream AITER.

AITER #7606 owns these kernels. This probe validates the contracts needed by
TokenSpeed; it does not register a serving provider or measure throughput.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.thirdparty.aiter.nvfp4 import (
    _prepare_native_nvfp4_inputs,
    apply_native_nvfp4_experts,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

# Missing the pinned dependency must fail this experiment, not report a skip.
from aiter.ops.moe_nvfp4 import NvFp4MoeWeights, moe_nvfp4

SHAPES = {
    "tp4_small": (768, 1),
    "tp4_decode": (768, 256),
    "tp8_decode": (384, 256),
    "tp4_prefill": (768, 2048),
    "tp8_prefill": (384, 2048),
}
HIDDEN, EXPERTS, TOPK = 6144, 128, 4


def _raw_weights(intermediate):
    def packed(rows, columns):
        return torch.randint(
            0, 256, (EXPERTS, rows, columns // 2), device="cuda", dtype=torch.uint8
        )

    def scales(rows, columns):
        return torch.randint(
            0x3F, 0x7F, (EXPERTS, rows, columns // 16), device="cuda", dtype=torch.uint8
        )

    return (
        packed(2 * intermediate, HIDDEN),
        scales(2 * intermediate, HIDDEN),
        packed(HIDDEN, intermediate),
        scales(HIDDEN, intermediate),
        torch.linspace(5e-5, 2e-4, EXPERTS * 2, device="cuda").reshape(EXPERTS, 2),
        torch.linspace(7e-5, 1.8e-4, EXPERTS, device="cuda"),
    )


def _inputs(tokens, scale):
    x = (torch.randn(tokens, HIDDEN, device="cuda") * scale).bfloat16()
    ids = torch.rand(tokens, EXPERTS, device="cuda").topk(TOPK, dim=-1).indices.int()
    routes = torch.rand(tokens, TOPK, device="cuda")
    routes /= routes.sum(dim=-1, keepdim=True)
    return x, ids, routes


def _decode(packed, scales, multiplier):
    # Independent E2M1 decoding, with the low nibble representing the first K.
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    values = table[codes].reshape(packed.shape[0], packed.shape[1] * 2)
    blocks = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return values * blocks * multiplier


def _reference(x, raw, ids, routes):
    w13, s13, w2, s2, g13, g2 = raw
    intermediate = w13.shape[1] // 2
    result = torch.zeros_like(x, dtype=torch.float32)
    xf = x.half().float()
    for expert in range(EXPERTS):
        tokens, slots = (ids == expert).nonzero(as_tuple=True)
        if not tokens.numel():
            continue
        gate = (
            xf[tokens]
            @ _decode(
                w13[expert, :intermediate], s13[expert, :intermediate], g13[expert, 0]
            ).T
        )
        up = (
            xf[tokens]
            @ _decode(
                w13[expert, intermediate:], s13[expert, intermediate:], g13[expert, 1]
            ).T
        )
        gate = gate.clamp(max=7)
        up = up.clamp(-7, 7)
        activation = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).half().float()
        contribution = activation @ _decode(w2[expert], s2[expert], g2[expert]).T
        result.index_add_(0, tokens, contribution * routes[tokens, slots, None])
    return result


def _check(actual, expected):
    assert torch.isfinite(actual).all()
    rms = expected.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    torch.testing.assert_close(
        actual.float() / rms, expected / rms, rtol=0.01, atol=0.015
    )
    print(
        json.dumps(
            {
                "normalized_rms_error": (
                    (actual.float() - expected).square().mean().sqrt()
                    / expected.square().mean().sqrt().clamp_min(1e-8)
                ).item()
            }
        ),
        flush=True,
    )


def _assert_reduce(weights, tokens):
    # Inspect the actual selected kernel, rather than assuming an environment
    # variable intended for FlyDSL also controls this HIP implementation.
    native = importlib.import_module("aiter.ops.moe_nvfp4")
    fallback = native.uses_fallback(tokens, TOPK, EXPERTS)
    first, second = native._pick(weights, tokens, TOPK, "bf16", fallback)
    assert second["reduce"], second["name"]
    print(
        json.dumps(
            {
                "tokens": tokens,
                "stage1": first["name"],
                "stage2": second["name"],
                "fallback": fallback,
            }
        ),
        flush=True,
    )


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("scale", [0.1, 3.0], ids=["low", "high"])
def test_native_arithmetic_and_graph(shape, scale):
    torch.manual_seed(9197)
    intermediate, tokens = SHAPES[shape]
    raw = _raw_weights(intermediate)
    weights = NvFp4MoeWeights(*raw)
    x, ids, routes = _inputs(tokens, scale)
    actual = moe_nvfp4(weights, x, ids, routes)
    _assert_reduce(weights, tokens)
    _check(actual, _reference(x, raw, ids, routes))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = moe_nvfp4(weights, x, ids, routes)
    for replay in range(3):
        next_x, next_ids, next_routes = _inputs(tokens, scale)
        # Routes are supplied, not normalized again by the expert kernel.
        next_routes *= 1.7 if replay == 1 else 1.0
        x.copy_(next_x)
        ids.copy_(next_ids)
        routes.copy_(next_routes)
        graph.replay()
        eager = moe_nvfp4(weights, x, ids, routes)
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        _check(captured, _reference(x, raw, ids, routes))


def _lifecycle(*, masked_routes):
    from torch_memory_saver import TorchMemorySaver

    torch.manual_seed(6127)
    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        weights = NvFp4MoeWeights(*_raw_weights(384))
        cases = [_inputs(tokens, 0.1) for tokens in (1, 17, 256, 2048)]
        if masked_routes:
            for x, ids, routes in cases:
                ids[:, 2:] = -1
                ids[0] = -1
                routes[ids < 0] = torch.nan
                x[0] = torch.nan

    def apply(x, ids, routes):
        if masked_routes:
            return apply_native_nvfp4_experts(x, weights, routes, ids)
        return moe_nvfp4(weights, x, ids, routes)

    persistent = [
        weights.w13,
        weights.w2,
        weights.s13,
        weights.s2,
        weights.g13,
        weights.g2,
    ]
    persistent += [tensor for case in cases for tensor in case]
    pointers = [tensor.data_ptr() for tensor in persistent]
    snapshots = [tensor.cpu() for tensor in persistent]
    for x, ids, routes in cases:
        expected = apply(x, ids, routes).cpu()
        _assert_reduce(weights, x.shape[0])
        for cycle in range(3):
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
            for tensor, pointer, snapshot in zip(persistent, pointers, snapshots):
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(
                    tensor.cpu(), snapshot, rtol=0, atol=0, equal_nan=True
                )
            actual = apply(x, ids, routes).cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            print(
                json.dumps(
                    {
                        "tokens": x.shape[0],
                        "cycle": cycle,
                        "ordinary_allocator_bytes": ordinary_bytes,
                    }
                ),
                flush=True,
            )


def test_native_release_resume():
    import torch_memory_saver

    source = (
        "import sys,runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[4])!r}); "
        f"runpy.run_path({__file__!r})['_lifecycle'](masked_routes=False)"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, "-c", source],
            check=True,
            timeout=1200,
            env=dict(os.environ),
        )


@pytest.mark.parametrize(
    "shape", ["tp4_decode", "tp8_decode", "tp4_prefill", "tp8_prefill"]
)
def test_native_padded_routes_and_graph(shape):
    torch.manual_seed(4918)
    intermediate, tokens = SHAPES[shape]
    raw = _raw_weights(intermediate)
    weights = NvFp4MoeWeights(*raw)
    x, ids, routes = _inputs(tokens, 0.1)
    # Warm the same adapter that will be captured, without passing -1 to AITER.
    apply_native_nvfp4_experts(x, weights, routes, ids)
    _assert_reduce(weights, tokens)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply_native_nvfp4_experts(x, weights, routes, ids)
    for replay in range(3):
        next_x, next_ids, next_routes = _inputs(tokens, 0.1)
        next_routes *= 1.7
        if replay == 0:
            # Include valid expert zero and several masked slots in one row.
            # Mapping every masked slot to zero loses routes in Opus sorting.
            next_ids[:] = torch.arange(TOPK, dtype=torch.int32, device="cuda")
        if replay == 1:
            next_ids.fill_(-1)
        else:
            next_ids[replay::3, 1:] = -1
            next_ids[0] = -1
        next_routes[next_ids < 0] = torch.nan
        next_x[(next_ids < 0).all(-1)] = torch.nan
        x.copy_(next_x)
        ids.copy_(next_ids)
        routes.copy_(next_routes)
        graph.replay()
        eager = apply_native_nvfp4_experts(x, weights, routes, ids)
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        _check(captured, _reference(x, raw, ids, routes))
        masked_rows = (ids < 0).all(-1)
        assert torch.count_nonzero(captured[masked_rows]) == 0
    print(
        "NATIVE_PADDED_ROUTES "
        + json.dumps(
            {
                "shape": shape,
                "passed": True,
                "graph_replays": 3,
                "all_masked_replays": 1,
                "masked_weight_nan": True,
                "masked_input_nan": True,
                "valid_expert_zero_collision_checked": True,
            }
        ),
        flush=True,
    )


@pytest.mark.parametrize(
    "case", ["masks4", "masks7", "strided", "far_stride", "far_columns"]
)
def test_native_route_preparation(case):
    torch.manual_seed(5823)
    topk = 7 if case == "masks7" else 4
    far_offset = case in ("far_stride", "far_columns")
    rows = 2 if far_offset else 2**topk
    hidden = 128
    if case == "far_stride":
        x = torch.empty_strided(
            (rows, hidden), (2**31 + 256, 1), device="cuda", dtype=torch.bfloat16
        )
    elif case == "far_columns":
        x = torch.empty_strided(
            (rows, hidden), (1, 2**25 + 32), device="cuda", dtype=torch.bfloat16
        )
    elif case == "strided":
        x = torch.empty((rows * 2, hidden * 2), device="cuda", dtype=torch.bfloat16)[
            ::2, ::2
        ]
    else:
        x = torch.empty((rows, hidden), device="cuda", dtype=torch.bfloat16)
    x.copy_(torch.randn(rows, hidden, device="cuda"))
    ids = torch.empty((rows * 2, topk * 2), device="cuda", dtype=torch.int32)[::2, ::2]
    ids[:] = torch.arange(topk, device="cuda", dtype=torch.int32)
    ids[1::2] += EXPERTS - topk
    weights = torch.empty((rows * 2, topk * 2), device="cuda")[::2, ::2]
    weights.copy_(torch.rand(rows, topk, device="cuda") * 1.7)
    live = (
        torch.arange(rows, device="cuda")[:, None] >> torch.arange(topk, device="cuda")
    ) & 1
    live = live.bool()
    ids[~live] = -1
    weights[~live] = torch.nan
    x[~live.any(-1)] = torch.nan
    prepared = _prepare_native_nvfp4_inputs(x, weights, ids, num_experts=EXPERTS)
    px, pw, pi = prepared
    torch.testing.assert_close(
        px, torch.where(live.any(-1, keepdim=True), x, 0), rtol=0, atol=0
    )
    torch.testing.assert_close(pw, torch.where(live, weights, 0), rtol=0, atol=0)
    torch.testing.assert_close(pi[live], ids[live], rtol=0, atol=0)
    assert ((pi >= 0) & (pi < EXPERTS)).all()
    assert (pi.sort(-1).values.diff(dim=-1) > 0).all()
    with assert_no_triton_compile():
        changed = _prepare_native_nvfp4_inputs(
            x[:1], weights[:1], ids[:1], num_experts=EXPERTS
        )
    for expected, actual in zip(prepared, changed, strict=True):
        torch.testing.assert_close(actual, expected[:1], rtol=0, atol=0)
    print(
        "NATIVE_ROUTE_PREPARATION "
        + json.dumps(
            {
                "case": case,
                "passed": True,
                "rows": rows,
                "topk": topk,
                "input_row_stride": x.stride(0),
                "input_column_stride": x.stride(1),
                "max_input_element_offset": (rows - 1) * x.stride(0)
                + (hidden - 1) * x.stride(1),
                "all_masks_checked": not far_offset,
                "specialization_reused": True,
            }
        ),
        flush=True,
    )


def test_native_padded_empty_batch():
    torch.manual_seed(1321)
    weights = NvFp4MoeWeights(*_raw_weights(384))
    x = torch.empty(0, HIDDEN, device="cuda", dtype=torch.bfloat16)
    ids = torch.empty(0, TOPK, device="cuda", dtype=torch.int32)
    routes = torch.empty(0, TOPK, device="cuda", dtype=torch.float32)
    result = apply_native_nvfp4_experts(x, weights, routes, ids)
    assert (
        result.shape == x.shape
        and result.dtype == x.dtype
        and result.device == x.device
    )


def test_native_padded_release_resume():
    import torch_memory_saver

    source = (
        "import sys,runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[4])!r}); "
        f"runpy.run_path({__file__!r})['_lifecycle'](masked_routes=True)"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, "-c", source],
            check=True,
            timeout=1200,
            env=dict(os.environ),
        )
