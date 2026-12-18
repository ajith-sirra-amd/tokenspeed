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


"""Gemma draft boundaries use the prepared Iris fusion without BF16 gain rounding."""

import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=180, suite="runtime-4gpu", exclusive_group="process-groups")

MAX_ROWS = 128
EPS = 1e-5


def _bf16_steps_apart(a, b):
    def ordered(x):
        bits = x.contiguous().view(torch.int16).int()
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return (ordered(a) - ordered(b)).abs()


def _worker(rank, world_size, rendezvous):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        _check_gemma_draft(rank, world_size, device)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [4, 8])
def test_gemma_draft_fusion(tmp_path, world_size):
    if not current_platform().is_cdna4 or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} gfx950 GPUs")
    pytest.importorskip("iris")
    mp.spawn(_worker, args=(world_size, f"file://{tmp_path}/init"), nprocs=world_size)


def _check_gemma_draft(rank, world_size, device):
    """Exercise both draft callers, FP32 offset, changing rows and graph reload."""
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        iris_lamport_residual_rmsnorm as gemma_kernel,
    )
    from tokenspeed_kernel.ops.communication.iris import (
        create_iris_state,
        iris_lamport_residual_rmsnorm,
        prepare_iris_lamport_residual_rmsnorm,
    )

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "tokenspeed-kernel/test")
    )
    from utils import assert_no_triton_compile

    from tokenspeed.runtime.distributed.mapping import DenseLayerMapping
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm
    from tokenspeed.runtime.models.dflash import reduce_norm
    from tokenspeed.runtime.models.dflash2 import _reduce_norm

    group = DenseLayerMapping(rank=rank, world_size=world_size, tp_size=world_size)
    all_reduce = create_iris_state(
        group=dist.group.WORLD,
        rank_in_group=rank,
        staged_max_numel=64 * 1024,
        producer_direct_max_numel=8 * 8192,
        dtype=torch.bfloat16,
        heap_size=None,
        device=device,
    )
    for width in (4096, 6144):
        state = prepare_iris_lamport_residual_rmsnorm(all_reduce, MAX_ROWS, width)
        torch.manual_seed(719)
        norm = GemmaRMSNorm(width, eps=EPS).to(device, torch.bfloat16)
        offset = (torch.randn(width, device=device) / 16).bfloat16()
        norm.weight.weight_loader(norm.weight, offset)
        kernels = []
        for rows in (8, 1, 32, 64, 128, 7):
            # Exactly representable partials isolate normalization error from
            # RCCL's different reduction order.
            cols = torch.arange(rows * width, device=device).view(rows, width)
            x = ((cols % 7 - 3) * (rank + 1) / 8).bfloat16()
            residual = torch.randn(rows, width, device=device).bfloat16()
            ctx = ForwardContext(
                attn_backend=None,
                token_to_kv_pool=None,
                bs=rows,
                num_extends=0,
                input_num_tokens=rows,
                forward_mode=None,
                output_layout=ForwardOutputLayout(0, 0, rows, 1),
            )

            def first():
                return reduce_norm(norm, x, residual, ctx, group, state, False)

            def second():
                return _reduce_norm(norm, x, residual, group, state)

            # Compile once at the first row count, not once per live batch.
            with assert_no_triton_compile(*kernels):
                out1 = first()
                out2 = second()
            if not kernels:
                kernels.append(gemma_kernel)
            # Same reduction epilogue with an explicit FP32 gain is bitwise
            # reference for adding the offset before any BF16 rounding.
            ref = iris_lamport_residual_rmsnorm(
                state,
                x,
                residual,
                norm.weight.float() + 1,
                EPS,
                weight_offset=0.0,
            )
            reduced = (cols % 7 - 3).float() * (world_size * (world_size + 1) / 16)
            expected, expected_residual = norm(reduced.bfloat16(), residual.clone())
            for got in (out1, out2):
                assert torch.equal(got[0], ref[0])
                assert torch.equal(got[1], expected_residual)
                assert _bf16_steps_apart(got[0], expected).max() <= 1
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = second()
            address = norm.weight.data_ptr()
            for update in (offset + 0.03125, offset):
                norm.weight.weight_loader(norm.weight, update)
                assert norm.weight.data_ptr() == address
                graph.replay()
                ref = iris_lamport_residual_rmsnorm(
                    state,
                    x,
                    residual,
                    norm.weight.float() + 1,
                    EPS,
                    weight_offset=0.0,
                )
                assert torch.equal(outputs[0], ref[0])
                assert torch.equal(outputs[1], ref[1])
        torch.cuda.synchronize()
        for mailbox in (state.scatter, state.gather):
            assert torch.all(mailbox.view(torch.int32) == -(1 << 31))
        dist.barrier()
