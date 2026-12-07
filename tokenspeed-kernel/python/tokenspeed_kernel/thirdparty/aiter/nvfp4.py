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

"""Optional routing adapter for the native NVFP4 experts from AITER #7606.

This module owns the optional dependency bridge used by the isolated integration
probe and explicit kernel provider. It does not change upstream expert arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel._triton import tl, triton

if TYPE_CHECKING:
    from aiter.ops.moe_nvfp4 import NvFp4MoeWeights


@dataclass(frozen=True)
class AiterNvfp4Weights:
    """Prepared native weights; all retained tensors belong to the caller's region."""

    native: NvFp4MoeWeights


def prepare_native_nvfp4_weights(
    packed13: torch.Tensor,
    scales13: torch.Tensor,
    globals13: torch.Tensor,
    packed2: torch.Tensor,
    scales2: torch.Tensor,
    globals2: torch.Tensor,
) -> AiterNvfp4Weights:
    """Shuffle canonical weights without re-quantizing or inverting decode scales.

    ``globals13`` and ``globals2`` already contain the loader's reciprocal
    checkpoint multipliers. Call inside the CPU-backed weights region so the
    upstream shuffles and any global-scale copies release/resume with the bank.
    """
    from aiter.ops.moe_nvfp4 import NvFp4MoeWeights

    return AiterNvfp4Weights(
        NvFp4MoeWeights(packed13, scales13, packed2, scales2, globals13, globals2)
    )


@triton.jit(
    do_not_specialize=[
        "stride_x_row",
        "stride_x_col",
        "stride_w_row",
        "stride_w_col",
        "stride_id_row",
        "stride_id_col",
    ]
)
def _prepare_native_nvfp4_inputs_kernel(
    x,
    route_weights,
    route_ids,
    prepared_x,
    prepared_weights,
    prepared_ids,
    stride_x_row,
    stride_x_col,
    stride_w_row,
    stride_w_col,
    stride_id_row,
    stride_id_col,
    HIDDEN: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slots = tl.arange(0, BLOCK_K)
    ids = tl.load(
        route_ids + row * stride_id_row + slots.to(tl.int64) * stride_id_col,
        mask=slots < TOPK,
        other=-1,
    )
    valid = (slots < TOPK) & (ids >= 0)
    # Opus stores one slot per (token, expert), so even zero-weight filler
    # routes must be distinct. Among IDs [0, topk), at least as many remain
    # unused as there are masked slots; pair them in increasing slot order.
    used = (
        tl.sum(((ids[:, None] == slots[None, :]) & valid[:, None]).to(tl.int32), axis=0)
        > 0
    )
    free = (slots < TOPK) & ~used
    free_rank = tl.cumsum(free.to(tl.int32), axis=0) - 1
    masked_rank = tl.cumsum(((slots < TOPK) & ~valid).to(tl.int32), axis=0) - 1
    replacement = tl.sum(
        tl.where(
            free[None, :] & (free_rank[None, :] == masked_rank[:, None]),
            slots[None, :],
            0,
        ),
        axis=1,
    )
    weights = tl.load(
        route_weights + row * stride_w_row + slots.to(tl.int64) * stride_w_col,
        mask=valid,
        other=0.0,
    )
    tl.store(
        prepared_ids + row * TOPK + slots,
        tl.where(valid, ids, replacement),
        mask=slots < TOPK,
    )
    tl.store(prepared_weights + row * TOPK + slots, weights, mask=slots < TOPK)
    columns = tl.arange(0, BLOCK_H)
    values = tl.load(
        x + row * stride_x_row + columns.to(tl.int64) * stride_x_col,
        mask=(columns < HIDDEN) & (tl.sum(valid.to(tl.int32), axis=0) > 0),
        other=0.0,
    )
    tl.store(prepared_x + row * HIDDEN + columns, values, mask=columns < HIDDEN)


def _prepare_native_nvfp4_inputs(x, route_weights, route_ids, *, num_experts):
    """Preserve live data and replace padding with distinct zero-weight routes."""
    if x.ndim != 2 or route_ids.ndim != 2 or route_weights.shape != route_ids.shape:
        raise ValueError("Expected a matrix of inputs and matching route matrices")
    if x.shape[0] != route_ids.shape[0]:
        raise ValueError("Every input row requires a row of routes")
    if (
        x.dtype != torch.bfloat16
        or route_ids.dtype != torch.int32
        or route_weights.dtype != torch.float32
    ):
        raise ValueError("Native NVFP4 requires BF16 inputs and FP32/int32 routes")
    if x.device != route_ids.device or x.device != route_weights.device:
        raise ValueError("Native NVFP4 inputs and routes must share a device")
    topk = route_ids.shape[1]
    if not 1 <= topk <= min(num_experts, 127):
        raise ValueError("Native NVFP4 requires 1 <= topk <= min(experts, 127)")
    prepared_x = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    prepared_weights = torch.empty(
        route_weights.shape, device=x.device, dtype=route_weights.dtype
    )
    prepared_ids = torch.empty(route_ids.shape, device=x.device, dtype=route_ids.dtype)
    if x.shape[0]:
        _prepare_native_nvfp4_inputs_kernel[(x.shape[0],)](
            x,
            route_weights,
            route_ids,
            prepared_x,
            prepared_weights,
            prepared_ids,
            *x.stride(),
            *route_weights.stride(),
            *route_ids.stride(),
            HIDDEN=x.shape[1],
            TOPK=topk,
            BLOCK_H=triton.next_power_of_2(x.shape[1]),
            BLOCK_K=triton.next_power_of_2(topk),
            num_warps=4,
        )
    return prepared_x, prepared_weights, prepared_ids


def apply_native_nvfp4_experts(
    x: torch.Tensor,
    weights: NvFp4MoeWeights,
    route_weights: torch.Tensor,
    route_ids: torch.Tensor,
) -> torch.Tensor:
    """Apply packed experts with zero contribution from negative padded routes.

    ``x`` is BF16 [tokens, hidden]. ``route_weights`` and ``route_ids`` are
    matching FP32/int32 [tokens, topk] tensors. Nonnegative IDs must be distinct
    within a row and reference the supplied expert bank. Negative IDs are padding;
    their weights, including NaN padding values, are ignored. Input rows with
    no valid routes are ignored as well, even if their activations are NaN.
    Return BF16 [tokens, hidden] with the supplied route weights, without
    renormalization.
    """
    from aiter.ops.moe_nvfp4 import moe_nvfp4

    prepared_x, prepared_weights, prepared_ids = _prepare_native_nvfp4_inputs(
        x, route_weights, route_ids, num_experts=weights.E
    )
    if x.shape[0] == 0:
        return prepared_x
    return moe_nvfp4(weights, prepared_x, prepared_ids, prepared_weights)
