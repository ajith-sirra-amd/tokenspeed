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

"""Experimental gfx950 scorer for NVFP4 MSA index rows.

Read the existing 128-token pages directly, use native E2M1 conversion, and
round the E4M3-scaled key to BF16 before MFMA. The cache format, causal mask,
forced blocks and FP32 score contract match the portable MSA scorer. This
launcher serves the gfx950 BF16-query/NVFP4-index path through the existing
MSA facade; other cache/query formats retain their current scoring kernels.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


def _score_metadata(grid, kernel, args):
    return {
        "name": kernel.name,
        "flops16": 2 * args["index_q"].numel() * args["max_blocks"] * 128,
        "bytes": grid[0] * args["max_blocks"] * 128 * args["stride_k_pos"],
    }


@gluon.jit
def _load_nvfp4_packed_rows(
    base, stride_row, DIM: gl.constexpr, DIRECT_LAYOUT: gl.constexpr
):
    # Match each lane's eight expanded BF16 values to the MFMA A operand.
    # This trades the old coalescing pattern for less cross-lane data movement.
    if DIRECT_LAYOUT:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [16, 4], [gl.num_warps(), 1], [1, 0]
        )
    else:
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [4, 16], [gl.num_warps(), 1], [1, 0]
        )
    rows = gl.arange(0, 128, layout=gl.SliceLayout(1, layout)).to(gl.int64)
    pairs = gl.arange(0, DIM // 2, layout=gl.SliceLayout(0, layout))
    packed = gl.load(base + rows[:, None] * stride_row + pairs[None, :])
    scales = gl.load(
        base + rows[:, None] * stride_row + DIM // 2 + pairs[None, :] // 8,
    )
    return packed, scales


@gluon.jit
def _decode_nvfp4_packed_rows(
    packed, scales, DIM: gl.constexpr, PACKED_CONVERSION: gl.constexpr
):
    # Keep the exact E4M3 scale and round the product once to BF16.
    scale = scales.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    values = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_f32_fp4 $0, $1, 1.0",
        "=v,v",
        [packed.to(gl.int32)],
        dtype=gl.int64,
        is_pure=True,
        pack=1,
    )
    if PACKED_CONVERSION:
        # Multiply both FP32 values with the exact E4M3 scale, then round and
        # pack once. Keep the pair in one register for the MFMA layout.
        scale_bits = scale.to(gl.int32, bitcast=True).to(gl.int64)
        values = gl.inline_asm_elementwise(
            "v_pk_mul_f32 $0, $1, $2 op_sel_hi:[1,0]",
            "=v,v,v",
            [values, scale_bits],
            dtype=gl.int64,
            is_pure=True,
            pack=1,
        )
        low = (values & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True)
        high = (values >> 32).to(gl.int32).to(gl.float32, bitcast=True)
        pair = gl.inline_asm_elementwise(
            "v_cvt_pk_bf16_f32 $0, $1, $2",
            "=v,v,v",
            [low, high],
            dtype=gl.int32,
            is_pure=True,
            pack=1,
        )
        values_bf16 = gl.inline_asm_elementwise(
            "",
            "=v,0,v",
            [gl.join(pair, pair)],
            dtype=gl.bfloat16,
            is_pure=True,
            pack=2,
        )
        return values_bf16.reshape((128, DIM))
    low = (values & 0xFFFFFFFF).to(gl.int32).to(gl.float32, bitcast=True)
    high = (values >> 32).to(gl.int32).to(gl.float32, bitcast=True)
    return gl.join(
        (low * scale).to(gl.bfloat16), (high * scale).to(gl.bfloat16)
    ).reshape((128, DIM))


@gluon.jit
def _load_nvfp4_rows(
    base,
    stride_row,
    DIM: gl.constexpr,
    PACKED_CONVERSION: gl.constexpr,
    DIRECT_LAYOUT: gl.constexpr,
):
    packed, scales = _load_nvfp4_packed_rows(base, stride_row, DIM, DIRECT_LAYOUT)
    return _decode_nvfp4_packed_rows(packed, scales, DIM, PACKED_CONVERSION)


@gluon.jit(launch_metadata=_score_metadata, do_not_specialize=["decode_query_len"])
def gluon_msa_nvfp4_decode_scores_gfx950(
    index_q,
    index_k_cache,
    scores,
    block_table,
    seq_lens,
    scale,
    decode_query_len,
    max_blocks,
    stride_q_n,
    stride_q_h,
    stride_k_page,
    stride_k_pos,
    stride_s_n,
    stride_s_h,
    stride_bt_b,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    QPAD: gl.constexpr,
    PACKED_Q: gl.constexpr,
    CHUNKS: gl.constexpr,
    INIT_BLOCKS: gl.constexpr,
    LOCAL_BLOCKS: gl.constexpr,
    REGISTER_PREFETCH: gl.constexpr,
    PACKED_CONVERSION: gl.constexpr,
    DIRECT_LAYOUT: gl.constexpr,
):
    request = gl.program_id(0).to(gl.int64)
    chunk = gl.program_id(1).to(gl.int64)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[gl.num_warps(), 1],
    )
    operand_a: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    operand_b: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    qcol = gl.arange(0, PACKED_Q, layout=gl.SliceLayout(0, operand_b))
    dim = gl.arange(0, DIM, layout=gl.SliceLayout(1, operand_b))
    qhead, qoffset = qcol // QPAD, qcol % QPAD
    query = gl.load(
        index_q
        + (request * decode_query_len + qoffset)[None, :] * stride_q_n
        + qhead[None, :] * stride_q_h
        + dim[:, None],
        mask=((qhead < HEADS) & (qoffset < decode_query_len))[None, :],
        other=0.0,
    )
    seq_len = gl.load(seq_lens + request).to(gl.int64)
    visible_blocks = gl.cdiv(gl.maximum(seq_len, 0), 128)
    per_chunk = gl.cdiv(visible_blocks, CHUNKS)
    first = chunk * per_chunk
    last = gl.minimum(first + per_chunk, visible_blocks)
    # Runtime lengths determine work within a fixed graph-compatible grid.
    out_cols = gl.arange(0, PACKED_Q, layout=gl.SliceLayout(0, mma))
    out_heads, out_queries = out_cols // QPAD, out_cols % QPAD
    live = (out_heads < HEADS) & (out_queries < decode_query_len)
    visible = gl.maximum(seq_len - decode_query_len + out_queries + 1, 0)
    row_blocks = gl.cdiv(visible, 128)
    key_rows = gl.arange(0, 128, layout=gl.SliceLayout(1, mma))
    table = block_table + request * stride_bt_b
    if first < last:
        if REGISTER_PREFETCH:
            first_page = gl.load(table + first).to(gl.int64)
            packed, scale_codes = _load_nvfp4_packed_rows(
                index_k_cache + first_page * stride_k_page,
                stride_k_pos,
                DIM,
                DIRECT_LAYOUT,
            )
        for block in range(first, last):
            if REGISTER_PREFETCH:
                key = _decode_nvfp4_packed_rows(
                    packed, scale_codes, DIM, PACKED_CONVERSION
                )
            else:
                page = gl.load(table + block).to(gl.int64)
                key = _load_nvfp4_rows(
                    index_k_cache + page * stride_k_page,
                    stride_k_pos,
                    DIM,
                    PACKED_CONVERSION,
                    DIRECT_LAYOUT,
                )
            key = gl.convert_layout(key, operand_a)
            if REGISTER_PREFETCH:
                # Uniform guards keep these loads vectorized. A broadcast scalar
                # mask otherwise scalarizes packed bytes and raises register use.
                # Issue the page loads after the layout conversion's LDS barriers.
                if block + 1 < last:
                    next_page = gl.load(table + block + 1).to(gl.int64)
                    next_packed, next_scales = _load_nvfp4_packed_rows(
                        index_k_cache + next_page * stride_k_page,
                        stride_k_pos,
                        DIM,
                        DIRECT_LAYOUT,
                    )
                else:
                    next_packed, next_scales = packed, scale_codes
            dots = (
                gl.amd.cdna4.mfma(
                    key, query, gl.zeros((128, PACKED_Q), gl.float32, mma)
                )
                * scale
            )
            dots = gl.where(
                (block * 128 + key_rows[:, None] < visible[None, :]) & live[None, :],
                dots,
                -float("inf"),
            )
            block_scores = gl.max(dots, axis=0)
            forced = (block < INIT_BLOCKS) | (
                (block >= gl.maximum(0, row_blocks - LOCAL_BLOCKS))
                & (block < row_blocks)
            )
            block_scores = gl.where(forced, float("inf"), block_scores)
            gl.store(
                scores
                + (request * decode_query_len + out_queries) * stride_s_n
                + out_heads * stride_s_h
                + block,
                block_scores,
                mask=live,
            )
            if REGISTER_PREFETCH:
                packed, scale_codes = next_packed, next_scales


def launch_gluon_msa_nvfp4_decode_scores_gfx950(
    query: torch.Tensor,
    cache: torch.Tensor,
    scores: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    decode_query_len: int,
    scale: float,
    init_blocks: int,
    local_blocks: int,
    chunks: int,
    register_prefetch: bool,
    packed_conversion: bool,
    direct_layout: bool,
    num_warps: int,
) -> None:
    """Write visible FP32 block scores into caller-owned storage.

    ``query`` is BF16 [batch * query_width, heads, dim], ``cache`` is uint8
    [pages, 128, dim * 9/16] with E2M1 bytes followed by E4M3 scale bytes.
    Table rows and sequence lengths use int32 or int64. Untouched score tails
    retain their caller-initialized -inf. No cache or scratch allocation occurs.
    ``chunks`` and ``register_prefetch`` are explicit experiment settings,
    fixed across graph replay. Prefetch retains the next compressed page in
    registers; it does not allocate scratch storage or change score arithmetic.
    ``packed_conversion`` selects paired FP32 multiply and BF16 rounding
    instructions, preserving the scalar codec bit for bit.
    ``direct_layout`` loads row/channel groups in the MFMA lane order; the
    cache storage and scoring arithmetic are unchanged. ``num_warps`` selects
    four or eight waves per CTA to measure register use against parallelism.
    """
    if query.ndim != 3 or cache.ndim != 3 or scores.ndim != 3:
        raise ValueError("Query, cache and scores must be three-dimensional")
    if block_table.ndim != 2 or block_table.shape[1] <= 0 or seq_lens.numel() == 0:
        raise ValueError("The batch and page table width must be positive")
    batch, dim, heads = seq_lens.numel(), query.shape[2], query.shape[1]
    if dim < 32 or dim & (dim - 1) or heads <= 0 or decode_query_len <= 0:
        raise ValueError(
            "Head dim must be a power of two >=32; heads and query width must be positive"
        )
    if query.shape[0] != batch * decode_query_len or query.stride(-1) != 1:
        raise ValueError(
            "Query rows must match the batch and width, with contiguous channels"
        )
    if cache.shape[1:] != (128, dim * 9 // 16) or cache.stride(-1) != 1:
        raise ValueError("Cache must contain 128-token packed NVFP4 pages")
    if (
        scores.shape != (query.shape[0], heads, block_table.shape[1])
        or scores.stride(-1) != 1
    ):
        raise ValueError("Scores must match query rows, heads and table width")
    if (
        block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.stride(-1) != 1
    ):
        raise ValueError("Block table must have one contiguous row per request")
    if seq_lens.ndim != 1 or not seq_lens.is_contiguous():
        raise ValueError("Sequence lengths must be a contiguous vector")
    if (
        query.dtype != torch.bfloat16
        or cache.dtype != torch.uint8
        or scores.dtype != torch.float32
    ):
        raise ValueError("Expected BF16 queries, packed uint8 cache, FP32 scores")
    if block_table.dtype not in (torch.int32, torch.int64) or seq_lens.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Page table and lengths must use integer storage")
    if num_warps not in (4, 8):
        raise ValueError("The launch experiment supports four or eight waves")
    if chunks <= 0 or init_blocks < 0 or local_blocks < 0:
        raise ValueError(
            "Chunks must be positive; forced block counts must be nonnegative"
        )
    if any(t.device != query.device for t in (cache, scores, block_table, seq_lens)):
        raise ValueError("All scoring tensors must be on the same device")
    qpad = triton.next_power_of_2(decode_query_len)
    gluon_msa_nvfp4_decode_scores_gfx950[(batch, chunks)](
        query,
        cache,
        scores,
        block_table,
        seq_lens,
        scale,
        decode_query_len,
        block_table.shape[1],
        query.stride(0),
        query.stride(1),
        cache.stride(0),
        cache.stride(1),
        scores.stride(0),
        scores.stride(1),
        block_table.stride(0),
        HEADS=heads,
        DIM=dim,
        QPAD=qpad,
        PACKED_Q=max(16, triton.next_power_of_2(heads * qpad)),
        CHUNKS=chunks,
        INIT_BLOCKS=init_blocks,
        LOCAL_BLOCKS=local_blocks,
        REGISTER_PREFETCH=register_prefetch,
        PACKED_CONVERSION=packed_conversion,
        DIRECT_LAYOUT=direct_layout,
        num_warps=num_warps,
    )
