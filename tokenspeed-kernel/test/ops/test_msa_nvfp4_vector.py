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

"""Direct index-score reductions versus decoded-key FP32 reference and graphs."""

import pytest
import torch
from test_msa_nvfp4_index import _reference
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.ops.attention.msa._triton.vector_decode import (
    _vector_decode_block_score_kernel,
)
from utils import assert_no_triton_compile

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    count = min(16, actual.shape[-1])
    torch.testing.assert_close(
        actual.topk(count, dim=-1).indices.sort(dim=-1).values,
        expected.topk(count, dim=-1).indices.sort(dim=-1).values,
        rtol=0,
        atol=0,
    )


def launch(
    query,
    cache,
    scores,
    table,
    seq,
    query_len,
    chunks,
    warps,
    block_q,
    init_blocks,
    local_blocks,
):
    _vector_decode_block_score_kernel[(seq.numel(), chunks)](
        query,
        cache,
        scores,
        table,
        seq,
        query_len,
        query.shape[-1] ** -0.5,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        cache.stride(0),
        cache.stride(1),
        scores.stride(0),
        scores.stride(1),
        scores.stride(2),
        table.stride(0),
        HEADS=query.shape[1],
        HEAD_DIM=query.shape[-1],
        BLOCK_Q=block_q,
        BLOCK_K=128,
        CHUNKS=chunks,
        INIT_BLOCKS=init_blocks,
        LOCAL_BLOCKS=local_blocks,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )


def reference_scores(query, dense, table, seq, query_len, init_blocks, local_blocks):
    # FP32 dot on the same decoded BF16 values. CPU avoids TF32 and provides
    # an independent accumulation implementation for these small test cases.
    query, dense, table, seq = [t.cpu() for t in (query, dense, table, seq)]
    out = torch.full((query.shape[0], query.shape[1], table.shape[1]), -torch.inf)
    for request, length in enumerate(seq.tolist()):
        pages = (max(length, 0) + 127) // 128
        for q in range(query_len):
            qid = request * query_len + q
            visible = max(length - query_len + q + 1, 0)
            qblocks = (visible + 127) // 128
            for b in range(pages):
                keys = dense[table[request, b]].float()
                logits = query[qid].float() @ keys.T * 128**-0.5
                logits[:, torch.arange(128) + b * 128 >= visible] = -torch.inf
                score = logits.amax(-1)
                if b < init_blocks or max(qblocks - local_blocks, 0) <= b < qblocks:
                    score[:] = torch.inf
                out[qid, :, b] = score
    return out


@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("query_len", [1, 3, 4])
@pytest.mark.parametrize("chunks", [4, 64])
def test_vector_score_reference_and_changed_length_graph(heads, query_len, chunks):
    torch.manual_seed(734)
    batch, pages = 4, 33
    values = torch.randn(batch * pages * 128, 128, dtype=torch.bfloat16, device="cuda")
    packed, dense = _reference(values)
    cache = packed.view(batch * pages, 128, 72)
    dense = dense.view(batch * pages, 128, 128)
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    query = torch.randn(
        batch * query_len, heads, 128, dtype=torch.bfloat16, device="cuda"
    )
    seq = torch.tensor([0, 1, 129, 4093], device="cuda", dtype=torch.int32)
    out = torch.full((batch * query_len, heads, pages), -torch.inf, device="cuda")

    def call():
        out.fill_(-torch.inf)
        launch(
            query,
            cache,
            out,
            table,
            seq,
            query_len,
            chunks,
            4,
            triton.next_power_of_2(query_len),
            1,
            2,
        )

    graph = capture(call)
    for lengths in ([0, 1, 129, 4093], [2045, 0, 4095, 128], [0, 1, 129, 4093]):
        seq.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        graph.replay()
        expected = reference_scores(query, dense, table, seq, query_len, 1, 2)
        compare(out.cpu(), expected)


def test_vector_score_reuses_compilation_for_live_query_width():
    torch.manual_seed(1734)
    values = torch.randn(256, 128, dtype=torch.bfloat16, device="cuda")
    packed, dense = _reference(values)
    cache = packed.view(2, 128, 72)
    table = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
    seq = torch.tensor([253], device="cuda", dtype=torch.int32)
    queries = torch.randn(4, 1, 128, dtype=torch.bfloat16, device="cuda")
    out = torch.full((4, 1, 2), -torch.inf, device="cuda")
    launch(queries, cache, out, table, seq, 4, 4, 4, 4, 0, 1)
    with assert_no_triton_compile(_vector_decode_block_score_kernel):
        for query_len in (1, 3, 4):
            out.fill_(-torch.inf)
            launch(queries, cache, out, table, seq, query_len, 4, 4, 4, 0, 1)
            expected = torch.full_like(out, -torch.inf, device="cpu")
            expected[:query_len] = reference_scores(
                queries[:query_len],
                dense.view(2, 128, 128),
                table,
                seq,
                query_len,
                0,
                1,
            )
            compare(out.cpu(), expected)


def test_vector_score_reads_cache_offset_beyond_int32():
    torch.manual_seed(9734)
    far_page = 2**31 // (128 * 72) + 1
    cache = torch.empty((far_page + 1, 128, 72), dtype=torch.uint8, device="cuda")
    values = torch.randn(128, 128, dtype=torch.bfloat16, device="cuda")
    packed, dense = _reference(values)
    cache[far_page].copy_(packed)
    table = torch.tensor([[far_page]], device="cuda", dtype=torch.int32)
    seq = torch.tensor([125], device="cuda", dtype=torch.int32)
    query = torch.randn(1, 1, 128, dtype=torch.bfloat16, device="cuda")
    out = torch.full((1, 1, 1), -torch.inf, device="cuda")
    launch(query, cache, out, table, seq, 1, 4, 4, 1, 0, 0)
    expected = reference_scores(
        query, dense.view(1, 128, 128), torch.zeros_like(table), seq, 1, 0, 0
    )
    compare(out.cpu(), expected)
