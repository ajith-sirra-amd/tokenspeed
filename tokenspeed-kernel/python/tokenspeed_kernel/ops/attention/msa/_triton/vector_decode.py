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

"""Experimental narrow-query FP4 index scores; no production dispatch."""

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.msa._triton.indexer import _load_nvfp4_index_rows


@triton.jit(do_not_specialize=["decode_query_len"])
def _vector_decode_block_score_kernel(
    index_q,
    index_k_cache,
    scores,
    block_table,
    seq_lens,
    decode_query_len,
    scale,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_page,
    stride_k_pos,
    stride_s_n,
    stride_s_h,
    stride_s_b,
    stride_bt_b,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CHUNKS: tl.constexpr,
    INIT_BLOCKS: tl.constexpr,
    LOCAL_BLOCKS: tl.constexpr,
):
    request = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1).to(tl.int64)
    seq_len = tl.load(seq_lens + request).to(tl.int64)
    visible_blocks = tl.cdiv(tl.maximum(seq_len, 0), BLOCK_K)
    blocks_per_chunk = tl.cdiv(visible_blocks, CHUNKS)
    first = chunk * blocks_per_chunk
    last = tl.minimum(first + blocks_per_chunk, visible_blocks)
    dims = tl.arange(0, HEAD_DIM)
    rows = tl.arange(0, BLOCK_K)
    # Keep each compact key tile in registers across query tokens/heads. A
    # scalar-query vector reduction avoids padding a matrix operand to an
    # MFMA tile. This changes reduction order, not decoded key values.
    for block in tl.range(first, last):
        page = tl.load(block_table + request * stride_bt_b + block).to(tl.int64)
        key = _load_nvfp4_index_rows(
            index_k_cache + page * stride_k_page, stride_k_pos, HEAD_DIM, BLOCK_K
        ).to(tl.float32)
        positions = block * BLOCK_K + rows
        for head in tl.static_range(HEADS):
            for query_offset in tl.static_range(BLOCK_Q):
                if query_offset < decode_query_len:
                    query_id = request * decode_query_len + query_offset
                    query = tl.load(
                        index_q
                        + query_id * stride_q_n
                        + head * stride_q_h
                        + dims * stride_q_d
                    ).to(tl.float32)
                    logits = tl.sum(key * query[None, :], axis=1) * scale
                    visible = tl.maximum(
                        seq_len - decode_query_len + query_offset + 1, 0
                    )
                    logits = tl.where(positions < visible, logits, -float("inf"))
                    score = tl.max(logits, axis=0)
                    query_blocks = tl.cdiv(visible, BLOCK_K)
                    forced = (block < INIT_BLOCKS) | (
                        (block >= tl.maximum(query_blocks - LOCAL_BLOCKS, 0))
                        & (block < query_blocks)
                    )
                    score = tl.where(forced, float("inf"), score)
                    tl.store(
                        scores
                        + query_id * stride_s_n
                        + head * stride_s_h
                        + block * stride_s_b,
                        score,
                    )
