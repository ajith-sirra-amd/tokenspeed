# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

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

"""Frozen prefill scorer from c89241782032a8bf1a0d47bcdd2a965f98c76749.

Only the function name differs. Preserve this diagnostic control so comparisons
cover changes to the original loop as well as partition count.
"""

from tokenspeed_kernel._triton import tl, triton


@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def parent_prefill_block_score_kernel(
    index_q,
    index_k_cache,
    scores,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    num_index_heads,
    scale,
    init_blocks: tl.constexpr,
    local_blocks: tl.constexpr,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_page,
    stride_k_pos,
    stride_k_d,
    stride_s_n,
    stride_s_h,
    stride_s_b,
    stride_bt_b,
    head_dim: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    query_tile = tl.program_id(0)
    batch_head = tl.program_id(1)
    request = batch_head // num_index_heads
    head = batch_head % num_index_heads

    query_start = tl.load(cu_seqlens_q + request)
    query_len = tl.load(cu_seqlens_q + request + 1) - query_start
    if query_tile * BLOCK_Q >= query_len:
        return

    seq_len = tl.load(seq_lens + request)
    prefix_len = tl.load(prefix_lens + request)
    query_offsets = query_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    query_positions = prefix_len + query_offsets
    query_mask = query_offsets < query_len
    dims = tl.arange(0, head_dim)
    key_offsets = tl.arange(0, BLOCK_K)

    query = tl.load(
        index_q
        + (query_start + query_offsets[:, None]) * stride_q_n
        + head * stride_q_h
        + dims[None, :] * stride_q_d,
        mask=query_mask[:, None],
        other=0.0,
    )
    block_table_row = block_table + request * stride_bt_b
    visible_end = tl.minimum(
        seq_len,
        prefix_len + (query_tile + 1) * BLOCK_Q,
    )

    for key_start in tl.range(0, visible_end, BLOCK_K):
        block = key_start // BLOCK_K
        page = tl.load(block_table_row + block).to(tl.int64)
        key_positions = key_start + key_offsets
        key = tl.load(
            index_k_cache
            + page * stride_k_page
            + key_offsets[None, :] * stride_k_pos
            + dims[:, None] * stride_k_d,
        )
        logits = tl.dot(query, key, out_dtype=tl.float32) * scale
        logits = tl.where(
            query_positions[:, None] >= key_positions[None, :],
            logits,
            -float("inf"),
        )
        block_scores = tl.max(logits, axis=1)
        query_blocks = query_positions // BLOCK_K
        forced_init = block < init_blocks
        forced_local = (block <= query_blocks) & (block > query_blocks - local_blocks)
        block_scores = tl.where(
            forced_init | forced_local,
            float("inf"),
            block_scores,
        )
        tl.store(
            scores
            + (query_start + query_offsets) * stride_s_n
            + head * stride_s_h
            + block * stride_s_b,
            block_scores,
            mask=query_mask,
        )
