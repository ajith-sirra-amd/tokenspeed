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

"""Block Top-K for MiniMax decode scores that reads only the visible blocks.

The decode scorer writes one FP32 score per 128-token block and leaves every
column past a request's last visible block at ``-inf``. The score buffer is as
wide as the page table, so under a long ``--max-model-len`` it is many times
wider than the live context. The general row Top-K scans (and sorts) the whole
width; this kernel walks only the visible columns and selects with a handful of
wave-wide reductions instead of a bitonic sort. It returns exactly what
``_topk_with_padding`` returns for the same scores: the same packed
``(ordered value, descending column)`` keys, so ties go to the lower column,
descending order, and ``-1`` for unselectable slots.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    _RADIX_TOPK_MIN_COLS,
    _fp32_to_ordered_key,
    _ordered_key_to_fp32,
)

# Columns one wave loads per step. 16 columns per lane keep the packed 64-bit
# keys in 32 VGPRs, and a single wave needs no cross-wave reduction.
_TILE = 1024
MAX_TOPK = 32


@triton.jit(
    do_not_specialize=["rows_per_request", "max_blocks", "stride_s", "stride_o"]
)
def _msa_block_topk_kernel(
    scores,
    out,
    seq_lens,
    rows_per_request,
    max_blocks,
    stride_s,
    stride_o,
    topk: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    request = row // rows_per_request
    seq_len = tl.load(seq_lens + request).to(tl.int64)
    # The latest speculative query sees every block of ``seq_len``; earlier
    # queries' later columns are -inf and could not be selected anyway.
    visible = tl.minimum(
        tl.maximum((seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE, 0), max_blocks
    ).to(tl.int32)

    slots = tl.arange(0, topk)
    # Zero is below every real key, whose column part is at least one.
    best_keys = tl.zeros((topk,), dtype=tl.uint64)
    row_scores = scores + row * stride_s
    for start in tl.range(0, visible, TILE):
        columns = start + tl.arange(0, TILE)
        values = tl.load(
            row_scores + columns, mask=columns < visible, other=-float("inf")
        )
        value_keys = _fp32_to_ordered_key(values).to(tl.uint64)
        # ``max_blocks - column`` is at least one for a visible column and
        # grows as the column falls, so a tie keeps the lower column.
        keys = (value_keys << 32) | (max_blocks - columns).to(tl.uint64)
        keys = tl.where(columns < visible, keys, 0)
        candidate = tl.max(keys, axis=0)
        weakest = tl.min(best_keys, axis=0)
        # Each round moves the tile's best remaining key into the slot of the
        # weakest kept key, so a tile adds at most ``topk`` keys and later
        # tiles of a long context usually stop after one reduction.
        while candidate > weakest:
            slot = tl.min(tl.where(best_keys == weakest, slots, topk), axis=0)
            best_keys = tl.where(slots == slot, candidate, best_keys)
            keys = tl.where(keys == candidate, 0, keys)
            candidate = tl.max(keys, axis=0)
            weakest = tl.min(best_keys, axis=0)

    best_keys = tl.sort(best_keys, dim=0, descending=True)
    columns = max_blocks - (best_keys & 0xFFFFFFFF).to(tl.int32)
    values = _ordered_key_to_fp32((best_keys >> 32).to(tl.uint32))
    selectable = (columns >= 0) & (columns < visible) & (values != -float("inf"))
    tl.store(out + row * stride_o + slots, tl.where(selectable, columns, -1))


def msa_block_topk_supported(max_blocks: int, topk: int) -> bool:
    """Whether :func:`msa_block_topk` serves a score width and selection size.

    Scores wide enough for the row Top-K's radix path (a padded width of
    ``_RADIX_TOPK_MIN_COLS``, a 4M-token context) keep that path: this kernel is
    checked against the sort path only.
    """
    return (
        0 < topk <= MAX_TOPK
        and topk & (topk - 1) == 0
        and triton.next_power_of_2(max(max_blocks, topk)) < _RADIX_TOPK_MIN_COLS
    )


def msa_block_topk(
    scores: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    topk: int,
    rows_per_request: int,
    block_size: int,
) -> torch.Tensor:
    """Select the ``topk`` highest-scoring visible blocks of every score row.

    Args:
        scores: FP32 ``[rows, max_blocks]`` block scores in request-major row
            order, ``rows_per_request`` consecutive rows per request. Columns
            at or past a request's visible block count must be ``-inf``.
        seq_lens: Integer ``[requests]`` visible token counts, contiguous.
        topk: Blocks to select; a power of two, at most ``MAX_TOPK``.
        rows_per_request: Score rows per request (query width times heads).
        block_size: Tokens per score column.

    Returns:
        Int32 ``[rows, topk]`` columns in descending score order (ties to the
        lower column), ``-1`` where fewer than ``topk`` columns are selectable.
        The values equal those of the general row Top-K on the same scores.
    """
    rows, max_blocks = scores.shape
    if scores.dtype != torch.float32 or scores.stride(1) != 1:
        raise ValueError("scores must be FP32 with unit column stride")
    if (
        seq_lens.ndim != 1
        or not seq_lens.is_contiguous()
        or seq_lens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("seq_lens must be a contiguous integer vector")
    if rows_per_request <= 0 or rows != seq_lens.numel() * rows_per_request:
        raise ValueError("score rows must equal requests times rows_per_request")
    if not msa_block_topk_supported(max_blocks, topk):
        raise ValueError(
            f"unsupported block Top-K: topk={topk} must be a power of two up to "
            f"{MAX_TOPK} and max_blocks={max_blocks} below the radix threshold"
        )
    out = torch.empty((rows, topk), dtype=torch.int32, device=scores.device)
    if rows:
        _msa_block_topk_kernel[(rows,)](
            scores,
            out,
            seq_lens,
            rows_per_request,
            max_blocks,
            scores.stride(0),
            out.stride(0),
            topk=topk,
            BLOCK_SIZE=block_size,
            TILE=_TILE,
            num_warps=1,
            num_stages=1,
        )
    return out


__all__ = ["MAX_TOPK", "msa_block_topk", "msa_block_topk_supported"]
