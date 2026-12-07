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

"""Score-preserving prefill partition checks, including the public indexer."""

import json
import math
import random
import statistics
from dataclasses import dataclass

import pytest
import torch
from amd.gfx950.ops.minimax_prefill_parent_reference import (
    parent_prefill_block_score_kernel,
)
from tokenspeed_kernel.ops.attention.dsa.triton import _topk_with_padding
from tokenspeed_kernel.ops.attention.msa._triton.indexer import (
    _prefill_block_score_kernel,
    minimax_indexer,
)
from utils import assert_no_triton_compile, is_cdna4

pytestmark = pytest.mark.skipif(not is_cdna4(), reason="gfx950 probe")
CASES = {
    "tiny": (1, [0], [1]),
    "far_page": (1, [0], [1]),
    "ragged": (1, [0, 2173, 8197], [0, 65, 129]),
    "cold_2048": (1, [0], [2048]),
    "heads4_128k": (4, [131072], [1024]),
    "long_128k": (1, [131072], [1024]),
    "long_512k": (1, [524157], [513]),
    "ragged_c64": (
        1,
        [8191 + 31 * i for i in range(64)],
        [1 + i % 16 for i in range(64)],
    ),
}
PARTITIONS = (1, 2, 4, 16, 64)


@dataclass
class Inputs:
    query: torch.Tensor
    cache: torch.Tensor
    table: torch.Tensor
    cumulative: torch.Tensor
    lengths: torch.Tensor
    prefixes: torch.Tensor
    query_lengths: list[int]
    prefix_lengths: list[int]

    def launch(self, scores, partitions, *, cache, kernel):
        scores.fill_(-torch.inf)
        self.score(scores, partitions, cache=cache, kernel=kernel)

    def score(self, scores, partitions, *, cache, kernel):
        heads = self.query.shape[1]
        grid = (
            math.ceil(max(self.query_lengths) / 64),
            len(self.query_lengths) * heads,
        )
        if partitions != 1:
            grid += (partitions,)
        kernel[grid](
            self.query,
            cache,
            scores,
            self.table,
            self.cumulative,
            self.lengths,
            self.prefixes,
            heads,
            128**-0.5,
            init_blocks=1,
            local_blocks=2,
            stride_q_n=self.query.stride(0),
            stride_q_h=self.query.stride(1),
            stride_q_d=self.query.stride(2),
            stride_k_page=cache.stride(0),
            stride_k_pos=cache.stride(1),
            stride_k_d=cache.stride(2),
            stride_s_n=scores.stride(0),
            stride_s_h=scores.stride(1),
            stride_s_b=scores.stride(2),
            stride_bt_b=self.table.stride(0),
            head_dim=128,
            BLOCK_Q=64,
            BLOCK_K=128,
            num_warps=8,
            num_stages=2,
        )


def make_inputs(name):
    heads, prefixes, lengths = CASES[name]
    blocks = [math.ceil((p + n) / 128) for p, n in zip(prefixes, lengths, strict=True)]
    pages = 1 + sum(blocks)
    mapping = torch.randperm(pages - 1, device="cuda", dtype=torch.int32) + 1
    table = torch.zeros(len(lengths), max(blocks), device="cuda", dtype=torch.int32)
    cursor = 0
    for row, count in enumerate(blocks):
        table[row, :count] = mapping[cursor : cursor + count]
        cursor += count
    cumulative = [0]
    for count in lengths:
        cumulative.append(cumulative[-1] + count)
    if name == "far_page":
        # Touch only two pages while the addressed element offset exceeds
        # int32. Allocation is about 4 GiB, without filling the intervening gap.
        cache = torch.empty_strided(
            (2, 128, 128), (2**31 + 16384, 128, 1), device="cuda", dtype=torch.bfloat16
        )
        cache[1].normal_()
    else:
        cache = torch.randn(pages, 128, 128, device="cuda", dtype=torch.bfloat16)
    cache[0].fill_(torch.nan)  # Reading a padded page must not produce a valid score.
    return Inputs(
        torch.randn(sum(lengths), heads, 128, device="cuda", dtype=torch.bfloat16),
        cache,
        table,
        torch.tensor(cumulative, device="cuda", dtype=torch.int32),
        torch.tensor(
            [p + n for p, n in zip(prefixes, lengths, strict=True)],
            device="cuda",
            dtype=torch.int32,
        ),
        torch.tensor(prefixes, device="cuda", dtype=torch.int32),
        lengths.copy(),
        prefixes.copy(),
    )


def check_oracle(case, scores):
    offset = 0
    for request, (prefix, count) in enumerate(
        zip(case.prefix_lengths, case.query_lengths, strict=True)
    ):
        if count == 0:
            continue
        for row in sorted({0, count // 2, count - 1}):
            position = prefix + row
            width = math.ceil((position + 1) / 128)
            physical = case.table[request, :width].long()
            keys = case.cache[physical].float().reshape(-1, 128)
            logits = case.query[offset + row].float() @ keys.T * (128**-0.5)
            logits[:, position + 1 :] = -torch.inf
            expected = logits.reshape(case.query.shape[1], width, 128).amax(-1)
            expected[:, 0] = torch.inf
            expected[:, max(0, width - 2) :] = torch.inf
            torch.testing.assert_close(
                scores[offset + row, :, :width], expected, rtol=2e-5, atol=2e-5
            )
            assert torch.isneginf(scores[offset + row, :, width:]).all()
        offset += count


def measure(case, scores):
    # Rotate over more than the cache capacity rather than repeatedly scoring
    # the same resident prefix. These are isolated MI350X diagnostics, not TPS.
    count = math.ceil(512 * 1024**2 / (case.cache.numel() * case.cache.element_size()))
    caches = [case.cache.clone() for _ in range(count)]
    graphs = {}
    for partitions in PARTITIONS:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for cache in caches:
                case.score(
                    scores, partitions, cache=cache, kernel=_prefill_block_score_kernel
                )
        graphs[partitions] = graph
        graph.replay()
    torch.cuda.synchronize()
    samples = {partitions: [] for partitions in PARTITIONS}
    rng = random.Random(9821)
    for _ in range(6):
        order = list(PARTITIONS)
        rng.shuffle(order)
        for partitions in order:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            graphs[partitions].replay()
            end.record()
            end.synchronize()
            samples[partitions].append(begin.elapsed_time(end) * 1000 / count)
    return {
        "scope": "Isolated score kernel, rotating cache addresses, interleaved graph timing; not serving throughput",
        "rotation_bytes": count * case.cache.numel() * case.cache.element_size(),
        "samples_us": samples,
        "median_us": {key: statistics.median(value) for key, value in samples.items()},
    }


@pytest.mark.parametrize("name", CASES)
def test_prefill_partition_scores_graph_and_timing(name):
    torch.manual_seed(938)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        case = make_inputs(name)
        shape = (*case.query.shape[:2], case.table.shape[1])
        baseline = torch.empty(shape, device="cuda", dtype=torch.float32)
        actual = torch.empty_like(baseline)
        case.launch(baseline, 1, cache=case.cache, kernel=_prefill_block_score_kernel)
        check_oracle(case, baseline)
        with assert_no_triton_compile(_prefill_block_score_kernel):
            for partitions in PARTITIONS:
                case.launch(
                    actual,
                    partitions,
                    cache=case.cache,
                    kernel=_prefill_block_score_kernel,
                )
                torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        selected = _topk_with_padding(
            baseline.flatten(0, 1), 16, seq_lens=None, enable_pdl=False
        )
        candidate = _topk_with_padding(
            actual.flatten(0, 1), 16, seq_lens=None, enable_pdl=False
        )
        torch.testing.assert_close(candidate, selected, rtol=0, atol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            case.launch(
                actual, 16, cache=case.cache, kernel=_prefill_block_score_kernel
            )
        original_prefixes = case.prefix_lengths.copy()
        original_table = case.table.clone()
        with assert_no_triton_compile(_prefill_block_score_kernel):
            for shrink in (129, 17, 0):
                case.query.normal_()
                case.prefix_lengths = [
                    max(0, prefix - shrink) for prefix in original_prefixes
                ]
                case.prefixes.copy_(
                    torch.tensor(case.prefix_lengths, device="cuda", dtype=torch.int32)
                )
                case.lengths.copy_(
                    case.prefixes
                    + torch.tensor(case.query_lengths, device="cuda", dtype=torch.int32)
                )
                case.table.copy_(
                    torch.where(
                        original_table > 0,
                        (original_table - 1 + shrink) % (case.cache.shape[0] - 1) + 1,
                        0,
                    )
                )
                graph.replay()
                case.launch(
                    baseline, 1, cache=case.cache, kernel=_prefill_block_score_kernel
                )
                torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
                check_oracle(case, actual)
        timing = (
            measure(case, actual)
            if name in ("heads4_128k", "long_128k", "long_512k")
            else None
        )
        print(
            "PREFILL_PARTITION "
            + json.dumps(
                {
                    "case": name,
                    "passed": True,
                    "partitions": PARTITIONS,
                    "graph_replays": 3,
                    "timing": timing,
                }
            ),
            flush=True,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


@pytest.mark.parametrize(
    "name",
    ["cold_2048", "ragged", "long_128k", "long_512k", "heads4_128k", "ragged_c64"],
)
def test_public_prefill_indexer_matches_single_partition(name):
    """Exercise cache writes, partition selection and top-k under graph replay."""
    torch.manual_seed(4378)
    case = make_inputs(name)
    slots = []
    for row, (prefix, count) in enumerate(
        zip(case.prefix_lengths, case.query_lengths, strict=True)
    ):
        positions = torch.arange(prefix, prefix + count, device="cuda")
        pages = case.table[row, positions // 128].long()
        slots.append(pages * 128 + positions % 128)
    slots = torch.cat(slots).int()
    new_keys = torch.randn(
        case.query.shape[0], 128, device="cuda", dtype=torch.bfloat16
    )
    reference_cache = case.cache.clone()
    scores = torch.empty(
        *case.query.shape[:2], case.table.shape[1], device="cuda", dtype=torch.float32
    )

    def selected():
        return minimax_indexer(
            case.query,
            new_keys,
            case.cache.view(-1, 128),
            slots,
            case.table,
            case.lengths,
            topk=16,
            scale=128**-0.5,
            init_blocks=1,
            local_blocks=2,
            cu_seqlens_q=case.cumulative,
            prefix_lens=case.prefixes,
            max_query_len=max(case.query_lengths),
            max_blocks=case.table.shape[1],
            enable_pdl=False,
        )

    def check(actual):
        reference_cache.view(-1, 128).index_copy_(0, slots.long(), new_keys)
        case.launch(
            scores, 1, cache=reference_cache, kernel=_prefill_block_score_kernel
        )
        expected = _topk_with_padding(
            scores.flatten(0, 1), 16, seq_lens=None, enable_pdl=False
        ).view_as(actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            case.cache, reference_cache, rtol=0, atol=0, equal_nan=True
        )

    check(selected())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = selected()
    with assert_no_triton_compile(_prefill_block_score_kernel):
        for _ in range(3):
            case.query.normal_()
            new_keys.normal_()
            graph.replay()
            check(actual)


@pytest.mark.parametrize("name", CASES)
def test_prefill_matches_frozen_parent(name):
    """Compare exact scores and top-k against the original pre-partition loop."""
    torch.manual_seed(9271)
    case = make_inputs(name)
    width = max(2049, case.table.shape[1])
    expanded = torch.zeros(
        len(case.query_lengths), width, dtype=torch.int32, device="cuda"
    )
    expanded[:, : case.table.shape[1]] = case.table
    case.table = expanded
    shape = (*case.query.shape[:2], width)
    parent = torch.empty(shape, dtype=torch.float32, device="cuda")
    candidate = torch.empty_like(parent)

    def score_both():
        case.launch(
            parent, 1, cache=case.cache, kernel=parent_prefill_block_score_kernel
        )
        case.launch(candidate, 64, cache=case.cache, kernel=_prefill_block_score_kernel)

    def check_both():
        torch.testing.assert_close(candidate, parent, rtol=0, atol=0)
        parent_topk = _topk_with_padding(
            parent.flatten(0, 1), 16, seq_lens=None, enable_pdl=False
        )
        candidate_topk = _topk_with_padding(
            candidate.flatten(0, 1), 16, seq_lens=None, enable_pdl=False
        )
        torch.testing.assert_close(candidate_topk, parent_topk, rtol=0, atol=0)

    score_both()
    check_both()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        score_both()
    original_prefixes = case.prefix_lengths.copy()
    with assert_no_triton_compile():
        for shrink, magnitude in ((129, 0.1), (17, 1.0), (0, 8.0)):
            case.query.normal_().mul_(magnitude)
            case.prefix_lengths = [max(0, p - shrink) for p in original_prefixes]
            case.prefixes.copy_(
                torch.tensor(case.prefix_lengths, dtype=torch.int32, device="cuda")
            )
            case.lengths.copy_(
                case.prefixes
                + torch.tensor(case.query_lengths, dtype=torch.int32, device="cuda")
            )
            graph.replay()
            check_both()
    print(
        "PREFILL_PARENT "
        + json.dumps(
            {
                "case": name,
                "passed": True,
                "parent_sha": "c89241782032a8bf1a0d47bcdd2a965f98c76749",
                "partitions": 64,
                "table_width": width,
                "graph_replays": 3,
                "exact_scores": True,
                "exact_topk": True,
                "specialization_reused": True,
            }
        ),
        flush=True,
    )
