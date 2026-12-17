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

"""The visible-block Top-K of MiniMax decode scores equals the row Top-K."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa._triton.topk import _topk_with_padding
from tokenspeed_kernel.ops.attention.msa._triton.topk import (
    _msa_block_topk_kernel,
    msa_block_topk,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")

_BLOCK = 128


def _scores(seq_lens, rows_per_request, max_blocks, *, ties, forced_init, forced_local):
    """Decode-scorer output: visible columns scored, the rest ``-inf``."""
    generator = torch.Generator().manual_seed(7)
    scores = torch.full(
        (len(seq_lens) * rows_per_request, max_blocks),
        -float("inf"),
        dtype=torch.float32,
    )
    for request, seq_len in enumerate(seq_lens):
        visible = min(-(-seq_len // _BLOCK), max_blocks)
        values = torch.randn((rows_per_request, visible), generator=generator)
        if ties:
            values = torch.round(values * 2) / 2
        rows = slice(request * rows_per_request, (request + 1) * rows_per_request)
        scores[rows, :visible] = values
        scores[rows, : min(forced_init, visible)] = float("inf")
        scores[rows, max(visible - forced_local, 0) : visible] = float("inf")
    return scores.cuda()


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("topk", [16, 32])
@pytest.mark.parametrize(
    "seq_lens,rows_per_request,max_blocks",
    [
        ([1, 129, 128 * 15], 2, 64),  # fewer visible blocks than topk
        ([128 * 150, 128 * 9, 0], 3, 200),  # empty request, one tile
        ([128 * 1024, 128 * 1500, 128 * 700], 4, 2048),  # several tiles
        ([128 * 8192], 8, 8192),  # 1M-token context
    ],
)
def test_block_topk_matches_row_topk(
    seq_lens, rows_per_request, max_blocks, topk, ties
):
    scores = _scores(
        seq_lens, rows_per_request, max_blocks, ties=ties, forced_init=1, forced_local=2
    )
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    actual = msa_block_topk(
        scores,
        lengths,
        topk=topk,
        rows_per_request=rows_per_request,
        block_size=_BLOCK,
    )
    expected = _topk_with_padding(scores, topk, seq_lens=None, enable_pdl=False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_block_topk_serves_changing_batches_without_compiling():
    from utils import assert_no_triton_compile

    def run(seq_lens, rows_per_request, max_blocks):
        scores = _scores(
            seq_lens,
            rows_per_request,
            max_blocks,
            ties=False,
            forced_init=1,
            forced_local=2,
        )
        lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
        return msa_block_topk(
            scores,
            lengths,
            topk=16,
            rows_per_request=rows_per_request,
            block_size=_BLOCK,
        )

    run([128 * 40, 128 * 70], 2, 128)
    with assert_no_triton_compile(_msa_block_topk_kernel):
        # Request count, row count, score width and lengths all change.
        run([128 * 33, 128 * 90, 128 * 17], 4, 4096)
        run([128 * 3], 8, 8192)


def test_block_topk_rejects_unsupported_inputs():
    scores = torch.zeros((4, 64), dtype=torch.float32, device="cuda")
    lengths = torch.full((2,), 128, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="unsupported block Top-K"):
        msa_block_topk(scores, lengths, topk=12, rows_per_request=2, block_size=_BLOCK)
    with pytest.raises(ValueError, match="unsupported block Top-K"):
        wide = torch.zeros((4, 32768), dtype=torch.float32, device="cuda")
        msa_block_topk(wide, lengths, topk=16, rows_per_request=2, block_size=_BLOCK)
    with pytest.raises(ValueError, match="rows_per_request"):
        msa_block_topk(scores, lengths, topk=16, rows_per_request=3, block_size=_BLOCK)
    with pytest.raises(ValueError, match="FP32"):
        msa_block_topk(
            scores.to(torch.bfloat16),
            lengths,
            topk=16,
            rows_per_request=2,
            block_size=_BLOCK,
        )
