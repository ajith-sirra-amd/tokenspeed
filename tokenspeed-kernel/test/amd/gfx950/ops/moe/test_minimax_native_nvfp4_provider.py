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

"""Qualify explicit native NVFP4 through the public MoE registry and loader."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from amd.gfx950.ops.moe.test_minimax_native_nvfp4_probe import (
    EXPERTS,
    HIDDEN,
    SHAPES,
    TOPK,
    _assert_reduce,
    _check,
    _inputs,
    _raw_weights,
    _reference,
)
from tokenspeed_kernel.ops.moe import moe_apply, moe_plan, moe_process_weights
from tokenspeed_kernel.ops.moe.aiter import aiter_nvfp4_process_weights
from tokenspeed_kernel.thirdparty.aiter.nvfp4 import AiterNvfp4Weights
from utils import is_cdna4

pytestmark = pytest.mark.skipif(not is_cdna4(), reason="gfx950 provider probe")


@dataclass(frozen=True)
class SwiGLU:
    alpha: float
    limit: float


class NativeExpertBank(torch.nn.Module):
    def __init__(self, raw):
        super().__init__()
        self.ep_size = 1
        self.w13_input_layout = "concatenated"
        self.swiglu_arg = SwiGLU(1.702, 7.0)
        self.swiglu_beta = 1.0
        self._moe_backend_state: AiterNvfp4Weights | None = None
        names = (
            "w13_weight",
            "w13_weight_scale",
            "w2_weight",
            "w2_weight_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
        )
        for name, tensor in zip(names, raw, strict=True):
            self.register_parameter(
                name, torch.nn.Parameter(tensor, requires_grad=False)
            )


def plan_for(intermediate, *, solution, expert_id_repeats):
    return moe_plan(
        "nvfp4",
        input_dtype=torch.bfloat16,
        activation="swiglu",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=intermediate,
        hidden=HIDDEN,
        num_experts=EXPERTS,
        top_k=TOPK,
        swiglu_form="generalized",
        activation_clamped=True,
        expert_id_repeats=expert_id_repeats,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
        solution=solution,
    )


@pytest.mark.parametrize(
    "shape", ["tp4_decode", "tp8_decode", "tp4_prefill", "tp8_prefill"]
)
def test_native_provider_registry_graph(shape):
    torch.manual_seed(7158)
    intermediate, tokens = SHAPES[shape]
    raw = _raw_weights(intermediate)
    bank = NativeExpertBank(raw)
    # Keep independent scale values so an accidental in-place inversion cannot
    # change both the provider and its reference in the same way.
    raw = (*raw[:4], raw[4].clone(), raw[5].clone())
    plan = plan_for(intermediate, solution="aiter_nvfp4", expert_id_repeats=False)
    assert plan["apply_kernel_name"] == "aiter_nvfp4_precomputed_moe_apply"
    automatic = plan_for(intermediate, solution=None, expert_id_repeats=False)
    assert automatic["apply_kernel_name"] == "aiter_mxfp8_precomputed_moe_apply"
    moe_process_weights(plan, bank)
    torch.testing.assert_close(bank.w13_weight_scale_2, raw[4], rtol=0, atol=0)
    torch.testing.assert_close(bank.w2_weight_scale_2, raw[5], rtol=0, atol=0)
    assert bank.w13_weight.dtype == bank.w2_weight.dtype == torch.uint8
    assert bank.w13_weight.numel() == raw[0].numel()
    assert bank.w2_weight.numel() == raw[2].numel()
    x, ids, routes = _inputs(tokens, 0.1)

    def apply():
        return moe_apply(plan, x, bank, None, topk_weights=routes, topk_ids=ids)

    _check(apply(), _reference(x, raw, ids, routes))
    _assert_reduce(bank._moe_backend_state.native, tokens)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = apply()
    for step in range(3):
        next_x, next_ids, next_routes = _inputs(tokens, 0.1)
        next_routes *= 1.7
        if step == 1:
            next_ids.fill_(-1)
        else:
            next_ids[:] = torch.arange(TOPK, dtype=torch.int32, device="cuda")
            next_ids[1::3, 1:] = -1
            next_ids[0] = -1
        next_routes[next_ids < 0] = torch.nan
        next_x[(next_ids < 0).all(-1)] = torch.nan
        x.copy_(next_x)
        ids.copy_(next_ids)
        routes.copy_(next_routes)
        graph.replay()
        eager = apply()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        _check(captured, _reference(x, raw, ids, routes))
        assert torch.count_nonzero(captured[(ids < 0).all(-1)]) == 0
    empty = moe_apply(
        plan, x[:0], bank, None, topk_weights=routes[:0], topk_ids=ids[:0]
    )
    assert empty.shape == (0, HIDDEN) and empty.dtype == torch.bfloat16
    print(
        "NATIVE_PROVIDER "
        + json.dumps(
            dict(
                shape=shape,
                passed=True,
                graph_replays=3,
                all_masked_replays=1,
                default_unchanged=True,
                globals_preserved=True,
                packed_storage=True,
                empty_checked=True,
                exact_graph_eager=True,
            )
        ),
        flush=True,
    )


def provider_lifecycle():
    from torch_memory_saver import TorchMemorySaver

    torch.manual_seed(7113)
    plan = plan_for(384, solution="aiter_nvfp4", expert_id_repeats=False)
    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        bank = NativeExpertBank(_raw_weights(384))
        moe_process_weights(plan, bank)
        cases = [_inputs(tokens, 0.1) for tokens in (1, 17, 256, 2048)]
        for x, ids, routes in cases:
            ids[:, 2:] = -1
            ids[0] = -1
            routes[ids < 0] = torch.nan
            x[0] = torch.nan
    persistent = list(bank.parameters()) + [t for case in cases for t in case]
    pointers = [t.data_ptr() for t in persistent]
    snapshots = [t.cpu() for t in persistent]
    for x, ids, routes in cases:
        expected = moe_apply(
            plan, x, bank, None, topk_weights=routes, topk_ids=ids
        ).cpu()
        _assert_reduce(bank._moe_backend_state.native, x.shape[0])
        for cycle in range(3):
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            saver.pause(tag="weights")
            torch.cuda.empty_cache()
            ordinary_bytes = sum(
                s["total_size"]
                for s in torch.cuda.memory_snapshot()
                if s["device"] == torch.cuda.current_device()
                and tuple(s["segment_pool_id"]) == (0, 0)
            )
            assert ordinary_bytes == 0, ordinary_bytes
            saver.resume(tag="weights")
            for tensor, pointer, snapshot in zip(
                persistent, pointers, snapshots, strict=True
            ):
                assert tensor.data_ptr() == pointer
                torch.testing.assert_close(
                    tensor.cpu(), snapshot, rtol=0, atol=0, equal_nan=True
                )
            actual = moe_apply(
                plan, x, bank, None, topk_weights=routes, topk_ids=ids
            ).cpu()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            print(
                json.dumps(
                    dict(
                        tokens=x.shape[0],
                        cycle=cycle,
                        ordinary_allocator_bytes=ordinary_bytes,
                    )
                ),
                flush=True,
            )


def test_native_provider_release_resume():
    import torch_memory_saver

    source = (
        "import sys,runpy; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[4])!r}); "
        f"runpy.run_path({__file__!r})['provider_lifecycle']()"
    )
    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [sys.executable, "-c", source],
            check=True,
            timeout=1200,
            env=dict(os.environ),
        )


@pytest.mark.parametrize(
    "invalid", ["ep", "alpha", "beta", "limit", "layout", "repeated_ids"]
)
def test_native_provider_rejects_unsupported(invalid):
    if invalid == "repeated_ids":
        from tokenspeed_kernel.selection import NoKernelFoundError

        with pytest.raises(NoKernelFoundError):
            plan_for(384, solution="aiter_nvfp4", expert_id_repeats=True)
        return
    bank = NativeExpertBank(_raw_weights(384))
    if invalid == "ep":
        bank.ep_size = 2
    elif invalid == "alpha":
        bank.swiglu_arg = SwiGLU(1.0, 7.0)
    elif invalid == "beta":
        bank.swiglu_beta = 0.0
    elif invalid == "limit":
        bank.swiglu_arg = SwiGLU(1.702, 6.0)
    elif invalid == "layout":
        bank.w13_input_layout = "interleaved"
    with pytest.raises(ValueError):
        aiter_nvfp4_process_weights({"activation": "swiglu"}, bank)
