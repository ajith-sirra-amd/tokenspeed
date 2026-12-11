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

"""Packed MiniMax index rows: codec, sparse selection and graph replay."""

import pytest
import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.numerics.torch.attention.msa import torch_msa_select_blocks
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _load_nvfp4_index_rows,
    _prefill_block_score_kernel,
    _prefill_key_partition,
    _store_index_k_kernel,
    minimax_indexer,
)
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import _e2m1_decode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@triton.jit
def _read_prefill_partitions(metadata, output, CHUNKS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    seq = tl.load(metadata + row * 3)
    prefix = tl.load(metadata + row * 3 + 1)
    tile = tl.load(metadata + row * 3 + 2)
    first, last = _prefill_key_partition(seq, prefix, tile, chunk, CHUNKS, 64, 128)
    tl.store(output + (row * CHUNKS + chunk) * 2, first)
    tl.store(output + (row * CHUNKS + chunk) * 2 + 1, last)


@pytest.mark.parametrize("chunks", [1, 2, 16])
def test_prefill_partition_bounds_cover_int32_limit(chunks):
    # Exercise the actual kernel's range calculation without scanning a
    # two-billion-token KV cache. Normal score and graph tests cover its loads.
    limit = 2**31 - 1
    cases = [(0, 0, 0), (1, 0, 0), (127, 0, 1), (129, 128, 0), (8191, 4096, 1)]
    cases += [
        (limit, limit - 7, 0),
        (limit, limit - 129, 1),
        (limit - 127, limit - 191, 0),
    ]
    metadata = torch.tensor(cases, device="cuda", dtype=torch.int32)
    output = torch.empty((len(cases), chunks, 2), device="cuda", dtype=torch.int64)
    _read_prefill_partitions[(len(cases), chunks)](metadata, output, chunks)
    for (seq, prefix, tile), intervals in zip(cases, output.tolist(), strict=True):
        visible = min(seq, prefix + (tile + 1) * 64)
        end = ((visible + 127) // 128) * 128
        assert intervals[0][0] == 0 and intervals[-1][1] == end
        assert all(0 <= first <= last <= end for first, last in intervals)
        assert all(first % 128 == last % 128 == 0 for first, last in intervals)
        assert all(left[1] == right[0] for left, right in zip(intervals, intervals[1:]))
    assert output[5, -1, 1].item() == 2**31


@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("chunks", [2, 8, 16])
def test_prefill_key_partitions_match_unsplit_graph(fp4, heads, chunks):
    torch.manual_seed(812)
    batch, pages, dim = 3, 64, 128
    source = torch.randn(batch * pages * 128, dim, device="cuda", dtype=torch.bfloat16)
    packed, dense = _reference(source)
    cache = (packed if fp4 else dense).view(batch * pages, 128, -1)
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    lengths = torch.tensor([129, 65, 0], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 129, 194, 194], device="cuda", dtype=torch.int32)
    seq = torch.tensor([4093, 8191, 0], device="cuda", dtype=torch.int32)
    prefix = seq - lengths
    queries = torch.randn(194, heads, dim, device="cuda", dtype=torch.bfloat16)
    scores = [
        torch.full((194, heads, pages), -float("inf"), device="cuda") for _ in range(2)
    ]

    def launch(output, partitions):
        output.fill_(-float("inf"))
        _prefill_block_score_kernel[(3, batch * heads, partitions)](
            queries,
            cache,
            output,
            table,
            cu,
            seq,
            prefix,
            heads,
            dim**-0.5,
            init_blocks=1,
            local_blocks=2,
            stride_q_n=queries.stride(0),
            stride_q_h=queries.stride(1),
            stride_q_d=queries.stride(2),
            stride_k_page=cache.stride(0),
            stride_k_pos=cache.stride(1),
            stride_k_d=cache.stride(2),
            stride_s_n=output.stride(0),
            stride_s_h=output.stride(1),
            stride_s_b=output.stride(2),
            stride_bt_b=table.stride(0),
            head_dim=dim,
            FP4=fp4,
            num_chunks=partitions,
            BLOCK_Q=64,
            BLOCK_K=128,
            num_warps=8,
            num_stages=2,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch(scores[0], 1)
        launch(scores[1], chunks)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch(scores[0], 1)
        launch(scores[1], chunks)
    for contexts in ([4093, 8191, 0], [129, 65, 0], [2045, 517, 0]):
        seq.copy_(torch.tensor(contexts, device="cuda", dtype=torch.int32))
        prefix.copy_(seq - lengths)
        graph.replay()
        torch.testing.assert_close(scores[1], scores[0], rtol=0, atol=0)


def _reference(x):
    blocks = x.float().reshape(-1, 8, 16)
    scales = (blocks.abs().amax(-1) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    values = blocks / scales.float().unsqueeze(-1)
    a = values.abs().clamp_max(6)
    code = sum(
        test.to(torch.uint8)
        for test in (
            a > 0.25,
            a >= 0.75,
            a > 1.25,
            a >= 1.75,
            a > 2.5,
            a >= 3.5,
            a > 5,
        )
    ) | (torch.signbit(values).to(torch.uint8) << 3)
    code = code.reshape(-1, 128)
    packed = torch.cat(
        (code[:, ::2] | (code[:, 1::2] << 4), scales.view(torch.uint8)), -1
    )
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    decoded = levels[(code & 7).long()] * torch.where((code & 8) != 0, -1.0, 1.0)
    decoded = (decoded.reshape(-1, 8, 16) * scales.float().unsqueeze(-1)).reshape(
        -1, 128
    )
    return packed, decoded.to(torch.bfloat16)


def _store(keys, cache, slots):
    _store_index_k_kernel[(keys.shape[0],)](
        keys,
        cache,
        slots,
        keys.stride(0),
        keys.stride(1),
        cache.stride(0),
        cache.stride(1),
        head_dim=128,
        BLOCK_D=128,
        ENABLE_PDL=False,
        FP4=True,
        num_warps=4,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_nvfp4_direct_store_matches_reference(dtype):
    torch.manual_seed(41)
    source = (torch.randn(17, 128, device="cuda") * 2).to(dtype)
    source[0].zero_()
    cache = torch.full((128, 72), 0xAB, dtype=torch.uint8, device="cuda")
    slots = torch.arange(17, device="cuda") * 3 + 1
    _store(source, cache, slots)
    expected, _ = _reference(source)
    torch.testing.assert_close(cache[slots], expected, rtol=0, atol=0)
    untouched = torch.ones(128, dtype=torch.bool, device="cuda")
    untouched[slots] = False
    assert (cache[untouched] == 0xAB).all().item()


def test_nvfp4_store_uses_64bit_offsets():
    # Just over 2 GiB of address space; only the far row is initialized/touched.
    slot = (2**31 // 72) + 9
    cache = torch.empty((slot + 1, 72), dtype=torch.uint8, device="cuda")
    source = torch.randn(1, 128, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor([slot], dtype=torch.int64, device="cuda")
    _store(source, cache, slots)
    torch.testing.assert_close(cache[-1:], _reference(source)[0], rtol=0, atol=0)


def test_nvfp4_store_reuses_compilation_across_batch_sizes():
    from utils import assert_no_triton_compile

    source = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    cache = torch.empty(128, 72, dtype=torch.uint8, device="cuda")
    slots = torch.arange(64, device="cuda") + 1
    _store(source, cache, slots)
    with assert_no_triton_compile(_store_index_k_kernel):
        for rows in (1, 4, 13, 32):
            _store(source[:rows], cache, slots[:rows])
    torch.testing.assert_close(cache[slots], _reference(source)[0], rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("query_len", [1, 4])
def test_nvfp4_index_prefill_and_decode_graph(heads, query_len):
    torch.manual_seed(91)
    length, dim, topk = 4093, 128, 16
    pages = (length + 127) // 128
    table = torch.randperm(pages, device="cuda", dtype=torch.int32)[None] + 1
    positions = torch.arange(length, device="cuda")
    slots = table[0, positions // 128].long() * 128 + positions % 128
    keys = torch.randn(length, dim, dtype=torch.bfloat16, device="cuda")
    cache = torch.zeros((pages + 1) * 128, 72, dtype=torch.uint8, device="cuda")
    queries = torch.randn(length, heads, dim, dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
    seq = torch.tensor([length], dtype=torch.int32, device="cuda")
    prefix = torch.zeros(1, dtype=torch.int32, device="cuda")
    kw = dict(
        topk=topk, scale=dim**-0.5, init_blocks=0, local_blocks=1, max_blocks=pages
    )
    selected = minimax_indexer(
        queries,
        keys,
        cache,
        slots,
        table,
        seq,
        cu_seqlens_q=cu,
        prefix_lens=prefix,
        max_query_len=length,
        **kw
    )
    packed, reference = _reference(keys)
    torch.testing.assert_close(cache[slots], packed, rtol=0, atol=0)
    for pos in (127, 128, 2047, 2048, length - 1):
        for h in range(heads):
            expected = torch_msa_select_blocks(
                queries[pos, h], reference, pos, block_size=128, topk=topk
            )
            assert set(selected[pos, h, : expected.numel()].tolist()) == set(
                expected.tolist()
            )

    def decode():
        return minimax_indexer(
            queries[-query_len:],
            keys[-query_len:],
            cache,
            slots[-query_len:],
            table,
            seq,
            decode_query_len=query_len,
            **kw
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = decode()
    for _ in range(3):
        queries[-query_len:].normal_()
        graph.replay()
        for row in range(query_len):
            pos = length - query_len + row
            for h in range(heads):
                expected = torch_msa_select_blocks(
                    queries[pos, h], reference, pos, block_size=128, topk=topk
                )
                assert set(output[row, h, : expected.numel()].tolist()) == set(
                    expected.tolist()
                )


@triton.jit
def _decode_e2m1_test(codes, output):
    offsets = tl.arange(0, 256)
    decoded = _e2m1_decode(tl.load(codes + offsets))
    tl.store(output + offsets, decoded)


def test_e2m1_decode_preserves_all_codes_and_signed_zero():
    codes = torch.arange(256, device="cuda", dtype=torch.int32).to(torch.uint8)
    output = torch.empty(256, device="cuda", dtype=torch.float32)
    _decode_e2m1_test[(1,)](codes, output)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    expected = levels[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)
    torch.testing.assert_close(
        output.view(torch.int32), expected.view(torch.int32), rtol=0, atol=0
    )


@triton.jit
def _decode_scaled_e2m1_test(scales, output):
    offsets = tl.arange(0, 2048)
    code = offsets // 128
    scale = tl.load(scales + offsets % 128).to(tl.float8e4nv, bitcast=True)
    tl.store(output + offsets, _e2m1_decode(code) * scale.to(tl.float32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_e2m1_decode_matches_all_positive_e4m3_scales(dtype):
    scales = torch.arange(128, device="cuda", dtype=torch.uint8)
    output = torch.empty((16, 128), device="cuda", dtype=dtype)
    _decode_scaled_e2m1_test[(1,)](scales, output)
    levels = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device="cuda",
    )
    expected = (levels[:, None] * scales.view(torch.float8_e4m3fn).float()[None, :]).to(
        dtype
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0, equal_nan=True)


@triton.jit
def _read_nvfp4_rows_test(
    cache, output, stride_row, DIM: tl.constexpr, ROWS: tl.constexpr
):
    values = _load_nvfp4_index_rows(cache, stride_row, DIM, ROWS)
    tl.store(
        output + tl.arange(0, ROWS)[:, None] * DIM + tl.arange(0, DIM)[None, :], values
    )


@pytest.mark.parametrize("dim,padding", [(16, 0), (128, 0), (128, 8), (256, 8)])
def test_nvfp4_compact_row_load_matches_reference(dim, padding):
    rows, half, groups = 32, dim // 2, dim // 16
    cache = torch.full(
        (rows, half + groups + padding), 0xCD, device="cuda", dtype=torch.uint8
    )
    payload = (
        (torch.arange(rows * half, device="cuda") % 256)
        .to(torch.uint8)
        .view(rows, half)
    )
    scales = (
        (torch.arange(rows * groups, device="cuda") % 128)
        .to(torch.uint8)
        .view(rows, groups)
    )
    cache[:, :half] = payload
    cache[:, half : half + groups] = scales
    output = torch.empty(rows, dim, device="cuda", dtype=torch.bfloat16)
    _read_nvfp4_rows_test[(1,)](cache, output, cache.stride(0), dim, rows)
    codes = torch.stack((payload & 15, payload >> 4), dim=-1).reshape(rows, dim)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    values = levels[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)
    expected = (
        values
        * scales.contiguous()
        .view(torch.float8_e4m3fn)
        .float()
        .repeat_interleave(16, dim=1)
    ).to(torch.bfloat16)
    torch.testing.assert_close(output, expected, atol=0, rtol=0, equal_nan=True)
    finite = ~torch.isnan(expected)
    torch.testing.assert_close(
        output.view(torch.int16)[finite],
        expected.view(torch.int16)[finite],
        atol=0,
        rtol=0,
    )
