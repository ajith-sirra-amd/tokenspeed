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

"""Exact metadata refresh, graph replay, strides and wide offsets."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

pytest.importorskip("torch_memory_saver")
if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.attention.msa.metadata import (  # isort: skip
    gluon_msa_decode_metadata_gfx950,
    launch_gluon_msa_decode_metadata_gfx950 as refresh,
)


@pytest.mark.parametrize(
    "batch,width,heads,pages",
    [(1, 1, 1, 7), (4, 8, 1, 8192), (8, 8, 2, 1025), (16, 8, 1, 8192), (7, 4, 1, 129)],
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_exact_values_and_untouched_guard_rows(batch, width, heads, pages, dtype):
    lengths = torch.arange(batch * 2, device="cuda", dtype=dtype)[::2]
    table = torch.randint(0, 1_000_000, (batch, pages * 2), device="cuda", dtype=dtype)[
        :, ::2
    ]
    out_lengths = torch.full((batch + 2,), -7, device="cuda", dtype=dtype)
    out_table = torch.full((batch + 2, pages * 2), -7, device="cuda", dtype=dtype)
    score_storage = torch.full((batch * width + 2, heads, pages), 7.0, device="cuda")
    scores = score_storage[1:-1]
    before, lengths_before = table.clone(), lengths.clone()
    refresh(lengths, table, out_lengths[1:-1], out_table[1:-1, ::2], scores)
    torch.testing.assert_close(out_lengths[1:-1], lengths, rtol=0, atol=0)
    torch.testing.assert_close(out_table[1:-1, ::2], table, rtol=0, atol=0)
    assert torch.isneginf(scores).all()
    assert (score_storage[[0, -1]] == 7).all()
    assert (out_lengths[[0, -1]] == -7).all()
    assert (out_table[[0, -1]] == -7).all()
    assert (out_table[:, 1::2] == -7).all()
    torch.testing.assert_close(table, before, rtol=0, atol=0)
    torch.testing.assert_close(lengths, lengths_before, rtol=0, atol=0)


def test_changed_metadata_is_read_on_every_graph_replay():
    lengths = torch.arange(4, device="cuda", dtype=torch.int32)
    table = torch.arange(4 * 65, device="cuda", dtype=torch.int32).view(4, 65)
    out_lengths, out_table = torch.empty_like(lengths), torch.empty_like(table)
    scores = torch.empty((32, 1, 65), device="cuda")
    refresh(lengths, table, out_lengths, out_table, scores)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refresh(lengths, table, out_lengths, out_table, scores)
    for delta in (7, 13, 31):
        lengths.add_(delta)
        table.add_(delta)
        scores.fill_(delta)
        graph.replay()
        torch.testing.assert_close(out_lengths, lengths, rtol=0, atol=0)
        torch.testing.assert_close(out_table, table, rtol=0, atol=0)
        assert torch.isneginf(scores).all()


def test_metadata_strides_can_cross_two_gib():
    # Offset arithmetic is in elements, so exceed INT32_MAX elements too.
    stride = 2**31 + 129
    table = torch.empty_strided((2, 129), (stride, 1), device="cuda", dtype=torch.int32)
    table[0].fill_(17)
    table[1].fill_(123)
    lengths = torch.tensor([7, 1025], device="cuda", dtype=torch.int32)
    out_lengths = torch.empty_like(lengths)
    out_table = torch.empty((2, 129), device="cuda", dtype=torch.int32)
    scores = torch.ones((16, 1, 129), device="cuda")
    refresh(lengths, table, out_lengths, out_table, scores)
    torch.testing.assert_close(out_table, table, rtol=0, atol=0)
    torch.testing.assert_close(out_lengths, lengths, rtol=0, atol=0)
    assert torch.isneginf(scores).all()


def test_runtime_counts_do_not_trigger_new_specializations():
    def inputs(batch, pages):
        return (
            torch.ones(batch, device="cuda", dtype=torch.int32),
            torch.ones((batch, pages), device="cuda", dtype=torch.int32),
            torch.empty(batch, device="cuda", dtype=torch.int32),
            torch.empty((batch, pages), device="cuda", dtype=torch.int32),
            torch.empty((batch * 8, 1, pages), device="cuda"),
        )

    first = inputs(4, 1024)
    refresh(*first)
    for batch, pages in [(1, 17), (8, 2048), (16, 8192), (7, 129)]:
        case = inputs(batch, pages)
        with assert_no_triton_compile(gluon_msa_decode_metadata_gfx950):
            refresh(*case)
        torch.testing.assert_close(case[2], case[0], rtol=0, atol=0)
        torch.testing.assert_close(case[3], case[1], rtol=0, atol=0)
        assert torch.isneginf(case[4]).all()


def test_exact_source_destination_alias():
    lengths = torch.arange(7, device="cuda", dtype=torch.int32)
    table = torch.arange(7 * 129, device="cuda", dtype=torch.int32).view(7, 129)
    expected_lengths, expected_table = lengths.clone(), table.clone()
    scores = torch.ones((56, 1, 129), device="cuda")
    refresh(lengths, table, lengths, table, scores)
    torch.testing.assert_close(lengths, expected_lengths, rtol=0, atol=0)
    torch.testing.assert_close(table, expected_table, rtol=0, atol=0)
    assert torch.isneginf(scores).all()
