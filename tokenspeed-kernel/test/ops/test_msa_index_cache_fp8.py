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

"""Unit-scale FP8 index storage, scoring, and changing graph inputs."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _decode_block_score_kernel,
    _prefill_block_score_kernel,
    _store_index_k_kernel,
    minimax_indexer,
)
from utils import assert_no_triton_compile

_BLOCK = 128
_DIM = 128
_TOPK = 16
_CASES = {
    "prefill": (1, [2173, 8197], [65, 129], 0),
    "prefill_heads4": (4, [0, 4001], [129, 3], 0),
    "decode": (1, [8197 + 17 * i for i in range(8)], [1] * 8, 1),
    "verify_c64": (1, [4093 + 3 * i for i in range(64)], [4] * 64, 4),
    "verify_heads4": (4, [10003, 8191, 2173], [4] * 3, 4),
    "long_128k": (1, [131061, 131079], [4, 4], 4),
}
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")


@dataclass
class IndexCase:
    query: torch.Tensor
    keys: torch.Tensor
    cache: torch.Tensor
    slots: torch.Tensor
    table: torch.Tensor
    lengths: torch.Tensor
    kwargs: dict
    prefixes: list[int]
    query_lengths: list[int]

    def run(self):
        return minimax_indexer(
            self.query,
            self.keys,
            self.cache,
            self.slots,
            self.table,
            self.lengths,
            topk=_TOPK,
            scale=_DIM**-0.5,
            init_blocks=1,
            local_blocks=2,
            **self.kwargs,
        )


def make_case(name: str, dtype: torch.dtype) -> IndexCase:
    heads, prefixes, query_lengths, decode_len = _CASES[name]
    total_lengths = [p + q for p, q in zip(prefixes, query_lengths, strict=True)]
    blocks = [(n + _BLOCK - 1) // _BLOCK for n in total_lengths]
    pages = 1 + sum(blocks)
    # Physical page order differs from logical order, with page zero untouched.
    physical = torch.randperm(pages - 1, device="cuda", dtype=torch.int64) + 1
    table = torch.zeros(len(blocks), max(blocks), dtype=torch.int32, device="cuda")
    start = 0
    slots = []
    for request, (prefix, count, width) in enumerate(
        zip(prefixes, query_lengths, blocks, strict=True)
    ):
        table[request, :width] = physical[start : start + width]
        start += width
        positions = torch.arange(prefix, prefix + count, device="cuda")
        slots.append(
            table[request, positions // _BLOCK].long() * _BLOCK + positions % _BLOCK
        )
    tokens = sum(query_lengths)
    query = torch.randn(tokens, heads, _DIM, dtype=torch.bfloat16, device="cuda")
    keys = torch.randn(tokens, _DIM, dtype=torch.bfloat16, device="cuda")
    cache = torch.randn(pages * _BLOCK, _DIM, dtype=torch.bfloat16, device="cuda").to(
        dtype
    )
    kwargs = {"max_blocks": max(blocks), "decode_query_len": decode_len}
    if not decode_len:
        cumulative = [0]
        for count in query_lengths:
            cumulative.append(cumulative[-1] + count)
        kwargs.update(
            cu_seqlens_q=torch.tensor(cumulative, dtype=torch.int32, device="cuda"),
            prefix_lens=torch.tensor(prefixes, dtype=torch.int32, device="cuda"),
            max_query_len=max(query_lengths),
        )
    return IndexCase(
        query,
        keys,
        cache,
        torch.cat(slots).contiguous(),
        table,
        torch.tensor(total_lengths, dtype=torch.int32, device="cuda"),
        kwargs,
        prefixes,
        query_lengths,
    )


def assert_oracle(
    case: IndexCase, selected: torch.Tensor, expected_cache: torch.Tensor
):
    offset = 0
    for request, (prefix, count) in enumerate(
        zip(case.prefixes, case.query_lengths, strict=True)
    ):
        positions = torch.arange(prefix + count, device="cuda")
        slots = (
            case.table[request, positions // _BLOCK].long() * _BLOCK
            + positions % _BLOCK
        )
        logical_keys = expected_cache[slots].float()
        samples = sorted({0, count // 2, count - 1, min(127, count - 1)})
        for row in samples:
            position = prefix + row
            width = (position + _BLOCK) // _BLOCK
            for head in range(case.query.shape[1]):
                logits = (
                    logical_keys[: position + 1]
                    @ case.query[offset + row, head].float()
                )
                logits *= _DIM**-0.5
                padded = torch.nn.functional.pad(
                    logits, (0, width * _BLOCK - position - 1), value=-torch.inf
                )
                scores = padded.reshape(width, _BLOCK).amax(dim=1)
                scores[0] = torch.inf
                scores[max(0, width - 2) :] = torch.inf
                actual = selected[offset + row, head].long()
                valid = actual[actual >= 0]
                assert valid.numel() == min(_TOPK, width)
                assert valid.unique().numel() == valid.numel()
                assert bool((valid < width).all())
                assert 0 in valid.tolist()
                assert all(
                    block in valid.tolist() for block in range(max(0, width - 2), width)
                )
                if width > _TOPK:
                    # Permit only a float-rounding tie at the selection boundary.
                    threshold = scores.topk(_TOPK).values[-1]
                    assert bool((scores[valid] >= threshold - 2e-5).all())
        offset += count


def assert_written_cache(case: IndexCase, before: torch.Tensor) -> torch.Tensor:
    expected = before.to(torch.bfloat16)
    expected[case.slots] = case.keys.to(case.cache.dtype).to(torch.bfloat16)
    torch.testing.assert_close(
        case.cache.view(torch.uint8),
        expected.to(case.cache.dtype).view(torch.uint8),
        atol=0,
        rtol=0,
    )
    return expected


@pytest.mark.parametrize("name", list(_CASES))
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
def test_index_cache_storage_scoring_and_graph(name, dtype):
    torch.manual_seed(1001)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        case = make_case(name, dtype)
        before = case.cache.clone()
        result = case.run()
        expected = assert_written_cache(case, before)
        assert_oracle(case, result, expected)
        kernels = (
            _store_index_k_kernel,
            _prefill_block_score_kernel,
            _decode_block_score_kernel,
        )
        # Warm eager launch and graph capture before changing contents in place.
        case.run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = case.run()
        original_table = case.table.clone()
        original_prefixes = case.prefixes.copy()
        with assert_no_triton_compile(*kernels):
            for replay in range(3):
                case.query.normal_()
                case.keys.normal_()
                # Rotate physical page identities, preserving the reserved zero
                # page. Cache and page/slot pointers remain stable for the graph.
                page_count = case.cache.shape[0] // _BLOCK - 1
                table = torch.where(
                    original_table > 0,
                    (original_table - 1 + replay + 1) % page_count + 1,
                    0,
                )
                case.table.copy_(table)
                case.prefixes = [
                    max(0, p - (1, 17, 129)[replay]) for p in original_prefixes
                ]
                slots = []
                for request, (prefix, count) in enumerate(
                    zip(case.prefixes, case.query_lengths, strict=True)
                ):
                    positions = torch.arange(prefix, prefix + count, device="cuda")
                    slots.append(
                        case.table[request, positions // _BLOCK].long() * _BLOCK
                        + positions % _BLOCK
                    )
                case.slots.copy_(torch.cat(slots))
                case.lengths.copy_(
                    torch.tensor(
                        [
                            p + q
                            for p, q in zip(
                                case.prefixes, case.query_lengths, strict=True
                            )
                        ],
                        dtype=torch.int32,
                        device="cuda",
                    )
                )
                if not case.kwargs["decode_query_len"]:
                    case.kwargs["prefix_lens"].copy_(
                        torch.tensor(case.prefixes, dtype=torch.int32, device="cuda")
                    )
                # Poison bytes which are future keys for this step; causal
                # scoring must still ignore them even when already in cache.
                before = torch.randn_like(case.cache, dtype=torch.bfloat16).to(dtype)
                case.cache.copy_(before)
                graph.replay()
                actual = captured.clone()
                expected = assert_written_cache(case, before)
                assert_oracle(case, actual, expected)
                # Identical arithmetic after exact FP8 -> BF16 conversion.
                reference = IndexCase(
                    case.query,
                    case.keys.to(dtype).to(torch.bfloat16),
                    before.to(torch.bfloat16),
                    case.slots,
                    case.table,
                    case.lengths,
                    case.kwargs,
                    case.prefixes,
                    case.query_lengths,
                )
                # The reference dtype has its own first compilation; it is
                # checked outside this no-new-specialization assertion below.
                if dtype == torch.bfloat16:
                    torch.testing.assert_close(
                        actual.sort(-1).values,
                        reference.run().sort(-1).values,
                        atol=0,
                        rtol=0,
                    )
        if dtype == torch.float8_e4m3fn:
            torch.testing.assert_close(
                actual.sort(-1).values, reference.run().sort(-1).values, atol=0, rtol=0
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
