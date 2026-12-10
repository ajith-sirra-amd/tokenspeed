# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unregistered sparse-prefill partition experiment; serving does not select it.

Each partition evaluates a disjoint slice of the selected logical KV blocks.
A second kernel combines normalized partial outputs with log-normalizer weights.
Caller-owned scratch buffers keep allocation out of the timed/graph path.
"""

import torch
from tokenspeed_kernel._triton import tl, triton


@triton.heuristics(
    {
        "BLOCK_D": lambda args: triton.next_power_of_2(args["head_dim"]),
        "BLOCK_H": lambda args: max(16, triton.next_power_of_2(args["gqa_group_size"])),
    }
)
@triton.jit(do_not_specialize_on_alignment=["seq_lens", "prefix_lens"])
def _split_prefill_kernel(
    query,
    key_cache,
    value_cache,
    selected_blocks,
    partial_output,
    partial_lse,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    num_kv_heads,
    gqa_group_size,
    head_dim,
    topk: tl.constexpr,
    scale,
    k_descale,
    v_descale,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_page,
    stride_k_h,
    stride_k_pos,
    stride_k_d,
    stride_v_page,
    stride_v_h,
    stride_v_pos,
    stride_v_d,
    stride_t_n,
    stride_t_h,
    stride_t_k,
    stride_o_c,
    stride_l_c,
    stride_l_n,
    stride_l_h,
    stride_o_n,
    stride_o_h,
    stride_o_d,
    stride_bt_b,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_FP8: tl.constexpr,
):
    query_offset = tl.program_id(0)
    kv_head = tl.program_id(1) % num_kv_heads
    chunk = tl.program_id(1) // num_kv_heads
    request = tl.program_id(2)

    query_start = tl.load(cu_seqlens_q + request)
    query_len = tl.load(cu_seqlens_q + request + 1) - query_start
    if query_offset >= query_len:
        return

    seq_len = tl.load(seq_lens + request)
    prefix_len = tl.load(prefix_lens + request)
    query_position = prefix_len + query_offset
    token = (query_start + query_offset).to(tl.int64)
    first_head = kv_head * gqa_group_size
    head_offsets = tl.arange(0, BLOCK_H)
    dims = tl.arange(0, BLOCK_D)
    head_mask = head_offsets < gqa_group_size
    dim_mask = dims < head_dim
    q = tl.load(
        query
        + token * stride_q_n
        + (first_head + head_offsets[:, None]) * stride_q_h
        + dims[None, :] * stride_q_d,
        mask=head_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    max_score = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_H,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
    key_offsets = tl.arange(0, BLOCK_K)
    block_table_row = block_table + request.to(tl.int64) * stride_bt_b
    selected_ptr = selected_blocks + token * stride_t_n + kv_head * stride_t_h
    visible_blocks = (query_position + BLOCK_K) // BLOCK_K
    selected_count = tl.minimum(topk, visible_blocks)
    scale_log2e = scale * 1.4426950408889634

    blocks_per_chunk: tl.constexpr = (topk + NUM_CHUNKS - 1) // NUM_CHUNKS
    start = chunk * blocks_per_chunk
    end = tl.minimum(start + blocks_per_chunk, selected_count)
    for selected_offset in tl.range(start, end):
        block = tl.load(selected_ptr + selected_offset * stride_t_k).to(tl.int32)
        # The indexer pads unselectable slots with -1; skip them instead of
        # indexing the page table with a negative block.
        page = tl.load(block_table_row + tl.maximum(block, 0)).to(tl.int64)
        key_positions = block * BLOCK_K + key_offsets
        key_mask = (key_positions <= query_position) & (block >= 0)
        key = tl.load(
            key_cache
            + page * stride_k_page
            + kv_head * stride_k_h
            + key_offsets[None, :] * stride_k_pos
            + dims[:, None] * stride_k_d,
            mask=dim_mask[:, None] & key_mask[None, :],
            other=0.0,
        )
        if USE_FP8:
            key = (key.to(tl.float32) * k_descale).to(q.dtype)
        logits = tl.dot(q, key, out_dtype=tl.float32) * scale_log2e
        logits = tl.where(
            head_mask[:, None] & key_mask[None, :],
            logits,
            -float("inf"),
        )
        block_max = tl.max(logits, axis=1)
        new_max = tl.maximum(max_score, block_max)
        # A fully masked block leaves new_max at -inf; exp2(-inf - -inf) is NaN.
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        probabilities = tl.exp2(logits - safe_max[:, None])
        correction = tl.exp2(max_score - safe_max)
        accumulator *= correction[:, None]
        normalizer = normalizer * correction + tl.sum(probabilities, axis=1)
        value = tl.load(
            value_cache
            + page * stride_v_page
            + kv_head * stride_v_h
            + key_offsets[:, None] * stride_v_pos
            + dims[None, :] * stride_v_d,
            mask=key_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        if USE_FP8:
            value = (value.to(tl.float32) * v_descale).to(q.dtype)
        accumulator += tl.dot(probabilities.to(value.dtype), value)
        max_score = new_max

    # Empty partitions contribute zero output and -inf log-normalizer.
    safe_normalizer = tl.where(normalizer > 0, normalizer, 1.0)
    accumulator /= safe_normalizer[:, None]
    lse = tl.where(normalizer > 0, max_score + tl.log2(safe_normalizer), -float("inf"))
    tl.store(
        partial_lse
        + chunk.to(tl.int64) * stride_l_c
        + token * stride_l_n
        + (first_head + head_offsets) * stride_l_h,
        lse,
        mask=head_mask,
    )
    tl.store(
        partial_output
        + chunk.to(tl.int64) * stride_o_c
        + token * stride_o_n
        + (first_head + head_offsets[:, None]) * stride_o_h
        + dims[None, :] * stride_o_d,
        accumulator,
        mask=head_mask[:, None] & dim_mask[None, :],
    )


@triton.heuristics({"BLOCK_D": lambda args: triton.next_power_of_2(args["head_dim"])})
@triton.jit
def _merge_prefill_kernel(
    partial_output,
    partial_lse,
    output,
    head_dim,
    stride_o_c,
    stride_o_n,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_n,
    stride_l_h,
    stride_out_n,
    stride_out_h,
    stride_out_d,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    chunks = tl.arange(0, NUM_CHUNKS).to(tl.int64)
    dims = tl.arange(0, BLOCK_D)
    lse = tl.load(
        partial_lse + chunks * stride_l_c + token * stride_l_n + head * stride_l_h
    )
    max_lse = tl.max(lse, axis=0)
    safe_max = tl.where(max_lse > -float("inf"), max_lse, 0.0)
    weights = tl.exp2(lse - safe_max)
    denominator = tl.sum(weights, axis=0)
    weights /= tl.where(denominator > 0, denominator, 1.0)
    partials = tl.load(
        partial_output
        + chunks[:, None] * stride_o_c
        + token * stride_o_n
        + head * stride_o_h
        + dims[None, :] * stride_o_d,
        mask=dims[None, :] < head_dim,
        other=0.0,
    )
    merged = tl.sum(partials * weights[:, None], axis=0)
    tl.store(
        output + token * stride_out_n + head * stride_out_h + dims * stride_out_d,
        merged,
        mask=dims < head_dim,
    )


@torch.no_grad()
def launch_split_prefill(
    query,
    key_cache,
    value_cache,
    selected_blocks,
    block_table,
    seq_lens,
    cu_seqlens_q,
    prefix_lens,
    output,
    partial_output,
    partial_lse,
    *,
    max_query_len: int,
    chunks: int,
    scale: float,
    k_descale: float,
    v_descale: float,
):
    """Write attention into output, using explicit [chunks,tokens,heads,dim] scratch.

    Inputs follow the existing MiniMax sparse prefill contract. The experiment
    supports BF16 queries, BF16/FP8-E4M3 KV pages of 128 tokens, and head dim 128.
    Chunks is an explicit, static experiment choice; no serving dispatch changes.
    """
    if chunks not in (1, 2, 4, 8):
        raise ValueError("chunks must be 1, 2, 4, or 8")
    tokens, heads, dim = query.shape
    kv_heads = key_cache.shape[1]
    if (
        dim != 128
        or key_cache.shape != value_cache.shape
        or key_cache.shape[2:] != (128, 128)
    ):
        raise ValueError("Expected matching 128-token KV pages and head dim 128")
    if (
        query.dtype != torch.bfloat16
        or key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn)
        or key_cache.dtype != value_cache.dtype
    ):
        raise ValueError("Expected BF16 Q and matching BF16 or FP8-E4M3 KV")
    if heads % kv_heads or selected_blocks.shape[:2] != (tokens, kv_heads):
        raise ValueError("Invalid grouped query or selected-block geometry")
    if output.shape != query.shape or output.dtype != query.dtype:
        raise ValueError("Output must match query shape/dtype")
    if (
        partial_output.shape != (chunks, tokens, heads, dim)
        or partial_output.dtype != torch.float32
        or partial_lse.shape != (chunks, tokens, heads)
        or partial_lse.dtype != torch.float32
    ):
        raise ValueError("Invalid FP32 scratch geometry")
    _split_prefill_kernel[(max_query_len, kv_heads * chunks, seq_lens.numel())](
        query,
        key_cache,
        value_cache,
        selected_blocks,
        partial_output,
        partial_lse,
        block_table,
        cu_seqlens_q,
        seq_lens,
        prefix_lens,
        kv_heads,
        heads // kv_heads,
        dim,
        topk=selected_blocks.shape[2],
        scale=scale,
        k_descale=k_descale,
        v_descale=v_descale,
        stride_q_n=query.stride(0),
        stride_q_h=query.stride(1),
        stride_q_d=query.stride(2),
        stride_k_page=key_cache.stride(0),
        stride_k_h=key_cache.stride(1),
        stride_k_pos=key_cache.stride(2),
        stride_k_d=key_cache.stride(3),
        stride_v_page=value_cache.stride(0),
        stride_v_h=value_cache.stride(1),
        stride_v_pos=value_cache.stride(2),
        stride_v_d=value_cache.stride(3),
        stride_t_n=selected_blocks.stride(0),
        stride_t_h=selected_blocks.stride(1),
        stride_t_k=selected_blocks.stride(2),
        stride_o_c=partial_output.stride(0),
        stride_o_n=partial_output.stride(1),
        stride_o_h=partial_output.stride(2),
        stride_o_d=partial_output.stride(3),
        stride_l_c=partial_lse.stride(0),
        stride_l_n=partial_lse.stride(1),
        stride_l_h=partial_lse.stride(2),
        stride_bt_b=block_table.stride(0),
        NUM_CHUNKS=chunks,
        BLOCK_K=128,
        USE_FP8=key_cache.dtype == torch.float8_e4m3fn,
        num_warps=4,
        num_stages=2,
    )
    _merge_prefill_kernel[(tokens, heads)](
        partial_output,
        partial_lse,
        output,
        dim,
        *partial_output.stride(),
        *partial_lse.stride(),
        *output.stride(),
        NUM_CHUNKS=chunks,
        num_warps=4,
    )
