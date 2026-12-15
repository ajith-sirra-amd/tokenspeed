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

"""Causal, ragged and graph-replayed gfx950 NVFP4 prefill scores."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

pytest.importorskip("torch_memory_saver")
if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.kvcache import (  # isort: skip
    torch_dequantize_fp4_kv,
    torch_quantize_fp4_kv,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.prefill_indexer import (  # isort: skip
    gluon_msa_nvfp4_prefill_scores_gfx950,
    launch_gluon_msa_nvfp4_prefill_scores_gfx950,
)


def reference(query, cache, table, lengths, prefixes, initial, local):
    dim = query.shape[-1]
    keys = torch_dequantize_fp4_kv(
        cache[..., : dim // 2], cache[..., dim // 2 :]
    ).float()
    expected = torch.full(
        (query.shape[0], query.shape[1], table.shape[1]),
        -torch.inf,
        device=query.device,
    )
    offset = 0
    for b, (length, prefix) in enumerate(zip(lengths, prefixes, strict=True)):
        if length:
            k = keys[table[b].long()].flatten(0, 1)
            dots = (
                torch.einsum("qhd,kd->qhk", query[offset : offset + length].float(), k)
                * dim**-0.5
            )
            positions = prefix + torch.arange(length, device=query.device)
            dots.masked_fill_(
                torch.arange(k.shape[0], device=query.device)[None, None, :]
                > positions[:, None, None],
                -torch.inf,
            )
            values = dots.reshape(length, query.shape[1], table.shape[1], 128).amax(-1)
            blocks = torch.arange(table.shape[1], device=query.device)
            row_blocks = positions // 128
            forced = (
                (blocks[None, :] < initial)
                | (
                    (blocks[None, :] <= row_blocks[:, None])
                    & (blocks[None, :] > row_blocks[:, None] - local)
                )
            ) & (blocks[None, :] <= row_blocks[:, None])
            values.masked_fill_(forced[:, None, :], torch.inf)
            expected[offset : offset + length] = values
        offset += length
    return expected


@pytest.mark.parametrize(
    "dim,heads,lengths",
    [
        (128, 1, [1, 0, 17]),
        (64, 2, [63, 1, 65]),
        (128, 1, [64, 129, 0]),
        (128, 1, [257, 3, 65]),
        (256, 2, [65, 17, 1]),
    ],
)
@pytest.mark.parametrize("initial,local", [(0, 0), (1, 2)])
def test_prefill_scores_and_changed_ragged_graph(dim, heads, lengths, initial, local):
    torch.manual_seed(77)
    batch, pages = len(lengths), 7
    values = torch.randn(batch * pages, 128, dim, device="cuda", dtype=torch.bfloat16)
    packed, scales = torch_quantize_fp4_kv(values)
    cache = torch.cat((packed, scales), -1).contiguous()
    query = torch.randn(sum(lengths), heads, dim, device="cuda", dtype=torch.bfloat16)
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    starts = torch.tensor(
        [0] + list(torch.tensor(lengths).cumsum(0).tolist()),
        device="cuda",
        dtype=torch.int32,
    )
    prefix = torch.tensor([129, 3, 257], device="cuda", dtype=torch.int32)
    total = prefix + torch.tensor(lengths, device="cuda", dtype=torch.int32)
    scores = torch.full((sum(lengths), heads, pages), -torch.inf, device="cuda")

    def launch():
        launch_gluon_msa_nvfp4_prefill_scores_gfx950(
            query,
            cache,
            scores,
            table,
            starts,
            total,
            prefix,
            max_query_len=max(lengths),
            scale=dim**-0.5,
            init_blocks=initial,
            local_blocks=local,
            block_q=64,
            chunks=4,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with assert_no_triton_compile(gluon_msa_nvfp4_prefill_scores_gfx950):
        with torch.cuda.graph(graph):
            launch()
    # Query boundaries change in-place while the total row count remains fixed.
    for ls, ps in [
        (lengths, [129, 3, 257]),
        (lengths[::-1], [0, 127, 385]),
        (lengths, [513, 0, 129]),
    ]:
        starts.copy_(
            torch.tensor(
                [0] + list(torch.tensor(ls).cumsum(0).tolist()),
                device="cuda",
                dtype=torch.int32,
            )
        )
        prefix.copy_(torch.tensor(ps, device="cuda", dtype=torch.int32))
        total.copy_(prefix + torch.tensor(ls, device="cuda", dtype=torch.int32))
        query.normal_()
        table.copy_(table.flip(1))
        scores.fill_(-torch.inf)
        graph.replay()
        torch.testing.assert_close(
            scores,
            reference(query, cache, table, ls, ps, initial, local),
            atol=2e-5,
            rtol=2e-5,
        )


def test_prefill_cache_byte_offset_exceeds_two_gibibytes():
    dim, stride = 128, 128 * 72
    last = (2**31 + stride - 1) // stride
    cache = torch.empty((last + 1, 128, 72), device="cuda", dtype=torch.uint8)
    cache[last, :, :64] = 0x22
    cache[last, :, 64:] = 0x38
    query = torch.ones((1, 1, dim), device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[last]], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([1], device="cuda", dtype=torch.int32)
    prefix = torch.tensor([0], device="cuda", dtype=torch.int32)
    scores = torch.full((1, 1, 1), -torch.inf, device="cuda")
    launch_gluon_msa_nvfp4_prefill_scores_gfx950(
        query,
        cache,
        scores,
        table,
        starts,
        lengths,
        prefix,
        max_query_len=1,
        scale=1.0,
        init_blocks=0,
        local_blocks=0,
        block_q=64,
        chunks=4,
    )
    torch.testing.assert_close(scores, torch.full_like(scores, 128.0), atol=0, rtol=0)
