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

"""Sampled-chain synthetic acceptance on AMD/NVIDIA, including graph replay."""

import dataclasses

import pytest
import torch

from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.env import global_server_args_dict


def _config(length):
    return SamplingBackendConfig(
        synthetic_acceptance_length=length,
        enable_speculative_sampling=True,
        enable_nan_detection=True,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
        max_bs=65,
        max_draft_tokens_per_req=4,
        max_req_pool_size=66,
        vocab_size=128,
        device="cuda",
        random_seed=48,
    )


def test_synthetic_backend_refuses_unrecorded_drafts():
    config = dataclasses.replace(_config(2.88), enable_speculative_sampling=False)
    with pytest.raises(ValueError, match="requires sampled draft chains"):
        TritonSamplingBackend(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires AMD or NVIDIA GPU")
@pytest.mark.parametrize("length", [1.0, 2.88, 4.0])
@pytest.mark.parametrize("route", ["no_filter", "top_k", "top_p", "mixed"])
def test_triton_synthetic_chain_graph_replay(monkeypatch, length, route):
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "synthetic"
    )
    backend = TritonSamplingBackend(_config(length))
    params = []
    for i in range(65):
        sp = SamplingParams(
            temperature=0.0 if i % 3 == 0 else 1.0,
            top_k=16 if route == "top_k" or (route == "mixed" and i % 2) else -1,
            top_p=0.9 if route in ("top_k", "top_p", "mixed") else 1.0,
        )
        sp.resolve_seed(f"synthetic-{i}")
        sp.normalize(None)
        params.append(sp)

    def prepare():
        backend.prepare_step(list(range(65)), list(range(1, 66)), params, 4)
        bootstrap = torch.zeros(64, dtype=torch.bool, device="cuda")
        bootstrap[0] = True
        backend.limit_synthetic_acceptance(bootstrap, 1)

    logits = torch.randn(256, 128, device="cuda")
    logits[:, 64:] = float("-inf")
    # Every forced draft is outside the target support: the natural verifier
    # would reject it, while the synthetic prefix must retain it.
    candidates = torch.randint(64, 128, (64, 4), dtype=torch.int32, device="cuda")
    draft_probs = torch.zeros(67, 4, 128, device="cuda")
    draft_probs[:, :, 64:] = 1 / 64
    info = SamplingBatchInfo(
        req_pool_indices=torch.arange(2, 66, device="cuda"),
        valid_cache_lengths=torch.arange(67, dtype=torch.int32, device="cuda"),
        draft_probs=draft_probs,
        batch_row_offset=1,
        vocab_size=128,
        device="cuda",
    )

    def verify():
        return backend.verify(
            LogitsProcessorOutput(next_token_logits=logits), info, candidates, tree=None
        )

    def check(tokens, lengths):
        expected = backend._synthetic_lengths[1:65]
        torch.testing.assert_close(lengths, expected)
        assert lengths[0].item() == 1
        for row, n in enumerate(lengths.tolist()):
            committed = tokens.view(64, 4)[row]
            assert committed[: n - 1].tolist() == candidates[row, 1:n].tolist()
            assert 0 <= committed[n - 1].item() < 64
            assert committed[n:].count_nonzero().item() == 0

    prepare()
    check(*verify())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare()
        verify()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    prepare()
    with torch.cuda.graph(graph):
        tokens, lengths = verify()
    observed = []
    for _ in range(64):
        prepare()
        graph.replay()
        check(tokens, lengths)
        observed.extend(lengths[1:].tolist())
    assert sum(observed) / len(observed) == pytest.approx(length, abs=0.025)
    info.draft_probs = None
    with pytest.raises(
        RuntimeError, match="requires recorded dense draft probabilities"
    ):
        verify()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires AMD or NVIDIA GPU")
@pytest.mark.parametrize("verify", [False, True])
def test_triton_nan_guard_graph_replay(verify):
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.nan_guard import NanGuard
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

    width = 4 if verify else 1
    config = dataclasses.replace(
        _config(2.88), synthetic_acceptance_length=2.88 if verify else None
    )
    backend = TritonSamplingBackend(config)
    params = [SamplingParams(temperature=1, seed=i) for i in (11, 12)]
    for param in params:
        param.normalize(None)
    logits = torch.zeros(2 * width, 128, device="cuda")
    output = LogitsProcessorOutput(next_token_logits=logits)
    info = SamplingBatchInfo(
        req_pool_indices=torch.tensor([1, 2], device="cuda"),
        valid_cache_lengths=torch.zeros(67, dtype=torch.int32, device="cuda"),
        draft_probs=torch.full((67, 4, 128), 1 / 128, device="cuda"),
        vocab_size=128,
        device="cuda",
    )
    candidates = torch.ones((2, width), dtype=torch.int32, device="cuda")
    guard = NanGuard(max_bs=2, device="cuda")
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        input_num_tokens=2 * width,
        forward_mode=ForwardMode.DECODE,
        bs=2,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, 2, width),
    )

    def prepare():
        guard.reset(2)
        backend.prepare_step([0, 1], [1, 2], params, width)

    def run():
        guard.audit_logits(output, ctx)
        if verify:
            return backend.verify(output, info, candidates, tree=None)
        return backend.sample(output, info)

    prepare()
    run()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prepare()
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    prepare()
    with torch.cuda.graph(graph):
        tokens, lengths = run()
    for corrupt_request in (None, 0, 1, None):
        prepare()
        logits.zero_()
        if corrupt_request is not None:
            logits[corrupt_request * width, 7] = float("nan")
        graph.replay()
        assert guard.flags.tolist() == [int(corrupt_request == i) for i in range(2)]
        assert torch.isfinite(logits).all().item()
        assert ((tokens >= 0) & (tokens < 128)).all().item()
        assert ((lengths >= 1) & (lengths <= width)).all().item()
