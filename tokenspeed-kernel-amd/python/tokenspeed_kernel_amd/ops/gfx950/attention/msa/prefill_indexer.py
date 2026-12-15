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

"""Experimental native NVFP4 conversion for causal MSA prefill scoring.

The caller owns the -inf initialized scores. Each tile scores one query
head against an independent range of 128-token pages. No cross-tile
reduction, cache write or scratch allocation is needed. Serving does not
select this experiment until its separate correctness and timing gates pass.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.indexer import _load_nvfp4_rows


def _metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit(launch_metadata=_metadata)
def gluon_msa_nvfp4_prefill_scores_gfx950(
    query,
    cache,
    scores,
    block_table,
    query_starts,
    seq_lens,
    prefix_lens,
    scale,
    stride_q_n,
    stride_q_h,
    stride_k_page,
    stride_k_pos,
    stride_s_n,
    stride_s_h,
    stride_bt_b,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    CHUNKS: gl.constexpr,
    INIT_BLOCKS: gl.constexpr,
    LOCAL_BLOCKS: gl.constexpr,
):
    tile = gl.program_id(0).to(gl.int64)
    request_head = gl.program_id(1).to(gl.int64)
    request, head = request_head // HEADS, request_head % HEADS
    chunk = gl.program_id(2).to(gl.int64)
    start = gl.load(query_starts + request).to(gl.int64)
    query_len = gl.load(query_starts + request + 1).to(gl.int64) - start
    if tile * BLOCK_Q >= query_len:
        return
    prefix = gl.load(prefix_lens + request).to(gl.int64)
    seq_len = gl.load(seq_lens + request).to(gl.int64)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[4, 1]
    )
    operand_a: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    operand_b: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    qidx = tile * BLOCK_Q + gl.arange(0, BLOCK_Q, layout=gl.SliceLayout(0, operand_b))
    dim = gl.arange(0, DIM, layout=gl.SliceLayout(1, operand_b))
    q = gl.load(
        query + (start + qidx)[None, :] * stride_q_n + head * stride_q_h + dim[:, None],
        mask=(qidx < query_len)[None, :],
        other=0.0,
    )
    visible_end = gl.minimum(seq_len, prefix + (tile + 1) * BLOCK_Q)
    visible_blocks = gl.cdiv(gl.maximum(visible_end, 0), 128)
    per_chunk = gl.cdiv(visible_blocks, CHUNKS)
    first = chunk * per_chunk
    last = gl.minimum(first + per_chunk, visible_blocks)
    out_q = tile * BLOCK_Q + gl.arange(0, BLOCK_Q, layout=gl.SliceLayout(0, mma))
    positions = prefix + out_q
    q_blocks = positions // 128
    key_rows = gl.arange(0, 128, layout=gl.SliceLayout(1, mma))
    table = block_table + request * stride_bt_b
    for block in range(first, last):
        page = gl.load(table + block).to(gl.int64)
        key = _load_nvfp4_rows(cache + page * stride_k_page, stride_k_pos, DIM)
        key = gl.convert_layout(key, operand_a)
        dots = (
            gl.amd.cdna4.mfma(key, q, gl.zeros((128, BLOCK_Q), gl.float32, mma)) * scale
        )
        dots = gl.where(
            block * 128 + key_rows[:, None] <= positions[None, :], dots, -float("inf")
        )
        values = gl.max(dots, axis=0)
        forced = (block < INIT_BLOCKS) | (
            (block <= q_blocks) & (block > q_blocks - LOCAL_BLOCKS)
        )
        values = gl.where(forced, float("inf"), values)
        gl.store(
            scores + (start + out_q) * stride_s_n + head * stride_s_h + block,
            values,
            mask=out_q < query_len,
        )


def launch_gluon_msa_nvfp4_prefill_scores_gfx950(
    query: torch.Tensor,
    cache: torch.Tensor,
    scores: torch.Tensor,
    block_table: torch.Tensor,
    query_starts: torch.Tensor,
    seq_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    *,
    max_query_len: int,
    scale: float,
    init_blocks: int,
    local_blocks: int,
    block_q: int,
    chunks: int,
) -> None:
    """Score packed NVFP4 index pages for ragged causal prefill queries.

    Query is BF16 [tokens, heads, dim]; cache is uint8
    [pages, 128, dim * 9/16]. Scores are caller-owned FP32
    [tokens, heads, table_width], initialized to -inf. The three contiguous
    integer metadata vectors describe query offsets, total lengths and cached
    prefix lengths. The caller ensures all visible pages fit the table and
    max_query_len covers every request. block_q and chunks are explicit
    experimental launch settings. The call allocates no tensor storage.
    """
    if query.ndim != 3 or cache.ndim != 3 or block_table.ndim != 2:
        raise ValueError("Expected 3-D query/cache and 2-D block table")
    tokens, heads, dim = query.shape
    batch, pages = block_table.shape
    if dim < 32 or dim & (dim - 1) or heads <= 0 or batch <= 0 or pages <= 0:
        raise ValueError(
            "Positive batch/heads/pages and power-of-two dimension >=32 required"
        )
    if (
        query.dtype != torch.bfloat16
        or cache.dtype != torch.uint8
        or scores.dtype != torch.float32
    ):
        raise ValueError("Expected BF16 query, packed uint8 cache and FP32 scores")
    if cache.shape[1:] != (128, dim * 9 // 16) or scores.shape != (
        tokens,
        heads,
        pages,
    ):
        raise ValueError(
            "Cache and score shapes must match query channels and table width"
        )
    if any(t.stride(-1) != 1 for t in (query, cache, scores, block_table)):
        raise ValueError("Channels, score blocks and table rows must be contiguous")
    if (
        query_starts.shape != (batch + 1,)
        or seq_lens.shape != (batch,)
        or prefix_lens.shape != (batch,)
    ):
        raise ValueError(
            "Ragged metadata must have one entry per request and a final query offset"
        )
    for t in (query_starts, seq_lens, prefix_lens, block_table):
        if t.dtype not in (torch.int32, torch.int64):
            raise ValueError("Lengths and page indices must use integer storage")
    if any(not t.is_contiguous() for t in (query_starts, seq_lens, prefix_lens)):
        raise ValueError("Metadata vectors must be contiguous")
    if any(
        t.device != query.device
        for t in (cache, scores, block_table, query_starts, seq_lens, prefix_lens)
    ):
        raise ValueError("All tensors must be on the same device")
    if max_query_len <= 0 or block_q < 16 or block_q & (block_q - 1) or chunks <= 0:
        raise ValueError(
            "Positive query bound/chunks and power-of-two query tile >=16 required"
        )
    if init_blocks < 0 or local_blocks < 0:
        raise ValueError("Forced block counts must be nonnegative")
    gluon_msa_nvfp4_prefill_scores_gfx950[
        (triton.cdiv(max_query_len, block_q), batch * heads, chunks)
    ](
        query,
        cache,
        scores,
        block_table,
        query_starts,
        seq_lens,
        prefix_lens,
        scale,
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        cache.stride(1),
        scores.stride(0),
        scores.stride(1),
        block_table.stride(0),
        HEADS=heads,
        DIM=dim,
        BLOCK_Q=block_q,
        CHUNKS=chunks,
        INIT_BLOCKS=init_blocks,
        LOCAL_BLOCKS=local_blocks,
        num_warps=4,
    )
