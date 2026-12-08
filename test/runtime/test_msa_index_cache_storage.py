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

"""MSA index storage follows the cache plan and survives memory release."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from test.ci_system.ci_register import register_cuda_ci
from test.runtime.models.test_minimax_m3 import _tiny_config

import pytest
import torch
from transformers import LlamaConfig

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig
from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.msa import MSATokenToKVPool
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import OrdinaryRecipe
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import pack
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(
    est_time=60,
    suite="runtime-1gpu",
    exclusive_gpu="Runs memory-saver release/resume checks in GPU subprocesses",
)


def runtime_config(path: Path, *, index_dtype: str | None, numerics: str):
    args = ServerArgs(
        model=str(path),
        device="cpu",
        dtype="bfloat16",
        attention_backend="triton",
        kv_cache_dtype="fp8_e4m3",
        msa_index_cache_dtype=index_dtype,
        numerics=numerics,
        max_num_seqs=4,
        max_model_len=4096,
        max_total_tokens=1024,
        chunked_prefill_size=128,
        enforce_eager=True,
        disable_prefill_graph=True,
        seed=0,
    )
    # The serving worker binds its rank before building attention/cache plans.
    args.mapping.rank = 0
    model = ModelConfig(
        str(path),
        dtype="bfloat16",
        context_length=4096,
        model_override_args="{}",
        server_args=args,
    )
    return args, model, MSAConfig.generate(args, model)


def write_minimax_config(path: Path):
    model = _tiny_config()
    model.architectures = ["MiniMaxM3SparseForConditionalGeneration"]
    model.save_pretrained(path)


def cache_plan(path: Path, *, index_dtype: str | None):
    args, model, config = runtime_config(path, index_dtype=index_dtype, numerics="auto")
    recipe = OrdinaryRecipe(
        family="msa",
        server_args=args,
        model_config=model,
        attn_config=config,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=64 * 1024**2,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=1,
    )
    groups = recipe.groups()
    layout = pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
    )
    return config, tuple(spec for spec, _ in groups), layout.bind(3)


def bind_pool(config, specs, plan, *, device: str, memory_saver: bool):
    arena = CacheArena(
        plan,
        device,
        cache_group_specs=specs,
        enable_memory_saver=memory_saver,
        backup_device_kv=True,
    )
    msa = config.component(MSAConfig)
    pool = MSATokenToKVPool(
        arena=arena,
        dtype=config.kv_cache_dtype,
        head_num=max(msa.num_kv_heads // msa.attn_tp_size, 1),
        head_dim=msa.head_dim,
        layer_num=len(msa.compute_layer_types),
        rank=0,
    )
    return arena, pool


@pytest.mark.parametrize(
    "index_dtype,expected",
    [
        (None, torch.bfloat16),
        ("bfloat16", torch.bfloat16),
        ("fp8_e4m3", torch.float8_e4m3fn),
    ],
)
def test_index_dtype_controls_real_plan_and_pool(tmp_path, index_dtype, expected):
    write_minimax_config(tmp_path)
    config, specs, plan = cache_plan(tmp_path, index_dtype=index_dtype)
    arena, pool = bind_pool(config, specs, plan, device="cpu", memory_saver=False)
    cache = pool.get_index_k_buffer(3)
    assert cache.dtype is expected
    assert pool.get_key_buffer(3).dtype is torch.float8_e4m3fn
    assert cache.data_ptr() == arena.field("layer.3.index_k").data_ptr()
    values = (
        torch.arange(cache.numel(), dtype=torch.float32).remainder(127) / 13 - 4
    ).reshape(cache.shape)
    encoded = values.to(torch.bfloat16).to(expected)
    cache.copy_(encoded)
    assert torch.equal(cache.view(torch.uint8), encoded.view(torch.uint8))
    with pytest.raises(RuntimeError, match="no index-key cache"):
        pool.get_index_k_buffer(0)
    field = plan.field("layer.3.index_k")
    assert (
        field.payload_bytes
        == plan.prefix_granularity * 128 * torch._utils._element_size(expected)
    )


def test_index_fp8_halves_only_index_bytes(tmp_path):
    write_minimax_config(tmp_path)
    bf16, _, old = cache_plan(tmp_path, index_dtype=None)
    fp8, _, new = cache_plan(tmp_path, index_dtype="fp8_e4m3")
    assert (
        old.field("layer.3.index_k").payload_bytes
        == 2 * new.field("layer.3.index_k").payload_bytes
    )
    assert old.lcm_block_bytes - new.lcm_block_bytes == old.prefix_granularity * 128
    for field in old.fields:
        if field.field_id != "layer.3.index_k":
            assert field.payload_bytes == new.field(field.field_id).payload_bytes
            assert field.dtype == new.field(field.field_id).dtype
    # One sparse layer out of four: 128 bytes saved per token / four layers.
    assert (
        bf16.component(MSAConfig).cache_cell_size(bf16)
        - fp8.component(MSAConfig).cache_cell_size(fp8)
        == 32
    )


def test_other_models_refuse_msa_storage_option(tmp_path):
    config = LlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=4,
        max_position_embeddings=4096,
    )
    config.architectures = ["LlamaForCausalLM"]
    config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="requires MiniMax sparse attention"):
        runtime_config(tmp_path, index_dtype="fp8_e4m3", numerics="auto")


def test_index_storage_rejects_unsupported_dtype_and_bitwise_precision_change(tmp_path):
    write_minimax_config(tmp_path)
    with pytest.raises(ValueError, match="Unsupported MSA index cache dtype"):
        runtime_config(tmp_path, index_dtype="mxfp8", numerics="auto")
    args, model, _ = runtime_config(tmp_path, index_dtype="fp8_e4m3", numerics="auto")
    args.numerics = "rl-bitwise"
    with pytest.raises(ValueError, match="bitwise numerics"):
        MSAConfig.generate(args, model)


def check_release_resume(path: Path, index_dtype: str):
    config, specs, plan = cache_plan(path, index_dtype=index_dtype)
    arena, pool = bind_pool(config, specs, plan, device="cuda", memory_saver=True)
    cache = pool.get_index_k_buffer(3)
    pointer = cache.data_ptr()
    source = (
        torch.arange(cache.numel(), dtype=torch.float32).remainder(127) / 13 - 4
    ).reshape(cache.shape)
    expected = source.to(torch.bfloat16).to(cache.dtype)
    cache.copy_(expected)
    for cycle in range(6):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        arena.memory_saver_adapter.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, (cycle, ordinary)
        arena.memory_saver_adapter.resume()
        assert cache.data_ptr() == pointer
        assert torch.equal(
            cache.cpu().view(torch.uint8), expected.view(torch.uint8)
        ), cycle


@pytest.mark.parametrize("index_dtype", ["bfloat16", "fp8_e4m3"])
def test_index_arena_survives_repeated_release(tmp_path, index_dtype):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU and memory-saver hooks")
    import torch_memory_saver

    write_minimax_config(tmp_path)
    with torch_memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; from test.runtime.test_msa_index_cache_storage import check_release_resume; "
                "import sys; check_release_resume(Path(sys.argv[1]), sys.argv[2])",
                str(tmp_path),
                index_dtype,
            ],
            check=True,
            timeout=300,
            cwd=Path(__file__).resolve().parents[2],
        )
