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

This module is used by the isolated integration probe. It does not register or
select a serving provider, and it does not change upstream expert arithmetic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from aiter.ops.moe_nvfp4 import NvFp4MoeWeights


def apply_native_nvfp4_experts(
    x: torch.Tensor,
    weights: NvFp4MoeWeights,
    route_weights: torch.Tensor,
    route_ids: torch.Tensor,
) -> torch.Tensor:
    """Apply packed experts with zero contribution from negative padded routes.

    ``x`` is BF16 [tokens, hidden]. ``route_weights`` and ``route_ids`` are
    matching FP32/int32 [tokens, topk] tensors. Nonnegative IDs must reference
    the supplied expert bank. Negative IDs are TokenSpeed padding sentinels;
    their weights, including NaN padding values, are ignored. Input rows with
    no valid routes are ignored as well, even if their activations are NaN.
    Return BF16 [tokens, hidden] with the supplied route weights, without
    renormalization.
    """
    from aiter.ops.moe_nvfp4 import moe_nvfp4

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
    if x.shape[0] == 0:
        return torch.empty_like(x)
    # The upstream small-batch sorter indexes its count array directly by ID.
    # Substitute a valid expert and zero contribution before that boundary.
    # Selection avoids 0 * NaN when a padded route weight is undefined.
    valid = route_ids >= 0
    valid_ids = torch.where(valid, route_ids, 0)
    valid_weights = torch.where(valid, route_weights, 0)
    # Fully masked graph rows may contain undefined activations. Expert zero
    # still computes for those rows, so zero weight alone cannot suppress NaN.
    valid_inputs = torch.where(valid.any(dim=-1, keepdim=True), x, 0)
    return moe_nvfp4(weights, valid_inputs, valid_ids, valid_weights)
