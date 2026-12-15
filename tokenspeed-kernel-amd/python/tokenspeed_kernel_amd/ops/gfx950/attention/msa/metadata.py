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

"""Experimental allocation-free refresh of MSA decode buffers on gfx950."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


def _metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit(
    launch_metadata=_metadata,
    do_not_specialize=(
        "batch",
        "pages",
        "score_count",
        "stride_seq",
        "stride_out_seq",
        "stride_page_b",
        "stride_page_p",
        "stride_out_b",
        "stride_out_p",
    ),
)
def gluon_msa_decode_metadata_gfx950(
    seq_lens,
    page_table,
    out_seq_lens,
    out_page_table,
    scores,
    batch,
    pages,
    score_count,
    stride_seq,
    stride_out_seq,
    stride_page_b,
    stride_page_p,
    stride_out_b,
    stride_out_p,
    BLOCK: gl.constexpr,
):
    pid = gl.program_id(0).to(gl.int64)
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([1], [64], [4], [0]))
    table_count = batch.to(gl.int64) * pages
    table_blocks = gl.cdiv(table_count, BLOCK)
    score_blocks = gl.cdiv(score_count.to(gl.int64), BLOCK)
    if pid < table_blocks:
        offsets = pid * BLOCK + lanes
        row, col = offsets // pages, offsets % pages
        values = gl.load(
            page_table + row * stride_page_b + col * stride_page_p,
            mask=offsets < table_count,
            other=0,
        )
        gl.store(
            out_page_table + row * stride_out_b + col * stride_out_p,
            values,
            mask=offsets < table_count,
        )
    elif pid < table_blocks + score_blocks:
        offsets = (pid - table_blocks) * BLOCK + lanes
        gl.store(scores + offsets, -float("inf"), mask=offsets < score_count)
    else:
        offsets = (pid - table_blocks - score_blocks) * BLOCK + lanes
        values = gl.load(seq_lens + offsets * stride_seq, mask=offsets < batch, other=0)
        gl.store(out_seq_lens + offsets * stride_out_seq, values, mask=offsets < batch)


def launch_gluon_msa_decode_metadata_gfx950(
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    out_seq_lens: torch.Tensor,
    out_page_table: torch.Tensor,
    scores: torch.Tensor,
) -> None:
    """Copy lengths/tables and clear scores in one launch, without allocations.

    Length vectors describe the same positive batch. Page tables share shape
    [batch, pages]; integer lengths/tables may have positive nonunit strides.
    Sources and their destinations use matching int32 or int64 dtypes and
    disjoint storage, or exactly alias the same elements. Partial overlap is
    not supported. Scores are contiguous FP32 [batch * query_width, heads, pages].
    All inputs reside on one device. Values in destination views outside this
    batch and every source element remain untouched. Counts and addressing
    strides are runtime values so changing a batch does not specialize kernels.
    Serving does not select this experimental entry point.
    """
    if (
        seq_lens.ndim != 1
        or out_seq_lens.shape != seq_lens.shape
        or seq_lens.numel() == 0
    ):
        raise ValueError("Expected matching nonempty length vectors")
    batch = seq_lens.numel()
    if (
        page_table.ndim != 2
        or page_table.shape[0] != batch
        or page_table.shape[1] <= 0
        or out_page_table.shape != page_table.shape
    ):
        raise ValueError("Expected matching nonempty [batch, pages] tables")
    for source, destination in [(seq_lens, out_seq_lens), (page_table, out_page_table)]:
        if (
            source.dtype not in (torch.int32, torch.int64)
            or destination.dtype != source.dtype
        ):
            raise ValueError("Source and destination must use matching integer dtypes")
    if (
        scores.ndim != 3
        or scores.dtype != torch.float32
        or not scores.is_contiguous()
        or scores.shape[0] < batch
        or scores.shape[0] % batch
        or scores.shape[1] <= 0
        or scores.shape[2] != page_table.shape[1]
    ):
        raise ValueError(
            "Expected contiguous FP32 [batch * query_width, heads, pages] scores"
        )
    tensors = (seq_lens, page_table, out_seq_lens, out_page_table, scores)
    if not seq_lens.is_cuda or any(t.device != seq_lens.device for t in tensors):
        raise ValueError("All buffers must reside on one GPU")
    if any(any(s <= 0 for s in t.stride()) for t in tensors):
        raise ValueError("Metadata buffers require positive strides")
    block = 1024
    grid = (
        triton.cdiv(page_table.numel(), block)
        + triton.cdiv(scores.numel(), block)
        + triton.cdiv(batch, block),
    )
    gluon_msa_decode_metadata_gfx950[grid](
        seq_lens,
        page_table,
        out_seq_lens,
        out_page_table,
        scores,
        batch,
        page_table.shape[1],
        scores.numel(),
        seq_lens.stride(0),
        out_seq_lens.stride(0),
        page_table.stride(0),
        page_table.stride(1),
        out_page_table.stride(0),
        out_page_table.stride(1),
        BLOCK=block,
        num_warps=4,
    )
