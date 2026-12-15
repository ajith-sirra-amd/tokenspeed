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

"""NVFP4 codec, causal block scores and changed-input graph replay on gfx950."""

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

pytest.importorskip("torch_memory_saver")
if not is_cdna4():
    pytest.skip("gfx950 is required", allow_module_level=True)

from tokenspeed_kernel.numerics.torch.kvcache import (  # isort: skip
    torch_quantize_fp4_kv,
)

from tokenspeed_kernel_amd._triton import gl, gluon  # isort: skip
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.indexer import (  # isort: skip
    _load_nvfp4_rows,
    gluon_msa_nvfp4_decode_scores_gfx950,
    launch_gluon_msa_nvfp4_decode_scores_gfx950,
)


def decode_torch(cache, dim):
    codes = cache[..., : dim // 2]
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=cache.device,
    )
    values = torch.stack(
        (lut[(codes & 15).long()], lut[(codes >> 4).long()]), -1
    ).flatten(-2)
    scales = (
        cache[..., dim // 2 :]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
        .repeat_interleave(16, -1)
    )
    return (values * scales).bfloat16()


@gluon.jit
def decode_rows(
    packed,
    output,
    DIM: gl.constexpr,
    PACKED_CONVERSION: gl.constexpr,
    DIRECT_LAYOUT: gl.constexpr,
):
    tile = _load_nvfp4_rows(
        packed, DIM * 9 // 16, DIM, PACKED_CONVERSION, DIRECT_LAYOUT
    )
    layout: gl.constexpr = tile.type.layout
    rows = gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
    dims = gl.arange(0, DIM, layout=gl.SliceLayout(0, layout))
    gl.store(output + rows[:, None] * DIM + dims[None, :], tile)


@pytest.mark.parametrize("packed_conversion", [False, True])
@pytest.mark.parametrize("direct_layout", [False, True])
@pytest.mark.parametrize("num_warps", [4, 8])
@pytest.mark.parametrize("dim", [64, 128, 256])
def test_native_codec_matches_every_finite_positive_scale_and_signed_fp4(
    dim, packed_conversion, direct_layout, num_warps
):
    # Each row covers every FP4 code in both nibbles, in opposite order.
    # Rows cover all positive finite E4M3 scales, including subnormals.
    packed = torch.empty((128, dim * 9 // 16), dtype=torch.uint8, device="cuda")
    codes = torch.arange(dim // 2, device="cuda").remainder(16).byte()
    packed[:, : dim // 2] = codes | ((15 - codes) << 4)
    packed[:, dim // 2 :] = (
        torch.arange(128, device="cuda").clamp_max(126).byte()[:, None]
    )
    got = torch.empty((128, dim), dtype=torch.bfloat16, device="cuda")
    decode_rows[(1,)](
        packed,
        got,
        DIM=dim,
        PACKED_CONVERSION=packed_conversion,
        DIRECT_LAYOUT=direct_layout,
        num_warps=num_warps,
    )
    assert torch.equal(
        got.view(torch.int16), decode_torch(packed, dim).view(torch.int16)
    )


def make_inputs(batch, width, heads, dim, pages):
    torch.manual_seed(181)
    values = torch.randn(batch * pages, 128, dim, device="cuda", dtype=torch.bfloat16)
    packed, scales = torch_quantize_fp4_kv(values)
    cache = torch.cat((packed, scales), -1).contiguous()
    table = torch.randperm(batch * pages, device="cuda", dtype=torch.int32).view(
        batch, pages
    )
    query = torch.randn(batch * width, heads, dim, device="cuda", dtype=torch.bfloat16)
    lens = torch.full((batch,), pages * 128 - 3, device="cuda", dtype=torch.int32)
    scores = torch.full((batch * width, heads, pages), -torch.inf, device="cuda")
    return query, cache, scores, table, lens


def reference(query, cache, table, lens, width, scale, initial, local):
    keys = decode_torch(cache, query.shape[-1]).float()
    want = torch.full(
        (query.shape[0], query.shape[1], table.shape[1]), -torch.inf, device="cuda"
    )
    for b, length in enumerate(lens.cpu().tolist()):
        for q in range(width):
            visible = max(length - width + q + 1, 0)
            blocks = (visible + 127) // 128
            for block in range(blocks):
                end = min(128, visible - block * 128)
                logits = keys[table[b, block], :end] @ query[b * width + q].float().T
                want[b * width + q, :, block] = (logits * scale).amax(0)
                if block < initial or block >= max(0, blocks - local):
                    want[b * width + q, :, block] = torch.inf
    return want


@pytest.mark.parametrize(
    "width,heads,dim", [(1, 1, 128), (3, 2, 64), (4, 1, 128), (8, 1, 128), (8, 2, 256)]
)
@pytest.mark.parametrize("initial,local", [(0, 0), (1, 2)])
@pytest.mark.parametrize("register_prefetch", [False, True])
@pytest.mark.parametrize("packed_conversion", [False, True])
@pytest.mark.parametrize("direct_layout", [False, True])
@pytest.mark.parametrize("num_warps", [4, 8])
def test_scores_match_reference_and_changed_length_graph(
    width,
    heads,
    dim,
    initial,
    local,
    register_prefetch,
    packed_conversion,
    direct_layout,
    num_warps,
):
    query, cache, scores, table, lens = make_inputs(2, width, heads, dim, 7)
    scale = dim**-0.5

    def launch():
        launch_gluon_msa_nvfp4_decode_scores_gfx950(
            query,
            cache,
            scores,
            table,
            lens,
            decode_query_len=width,
            scale=scale,
            init_blocks=initial,
            local_blocks=local,
            chunks=4,
            register_prefetch=register_prefetch,
            packed_conversion=packed_conversion,
            direct_layout=direct_layout,
            num_warps=num_warps,
        )

    # Warmup covers the compile; the launch contract remains unchanged during
    # graph replay even when page mappings, queries and visible lengths change.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with assert_no_triton_compile(gluon_msa_nvfp4_decode_scores_gfx950):
        with torch.cuda.graph(graph):
            launch()
    for lengths in ([893, 772], [width, 258], [0, 641], [893, 772]):
        lens.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        query.normal_()
        table.copy_(table.flip(1))
        scores.fill_(-torch.inf)
        graph.replay()
        expected = reference(query, cache, table, lens, width, scale, initial, local)
        torch.testing.assert_close(scores, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("register_prefetch", [False, True])
@pytest.mark.parametrize("packed_conversion", [False, True])
@pytest.mark.parametrize("direct_layout", [False, True])
@pytest.mark.parametrize("num_warps", [4, 8])
def test_cache_page_offset_exceeds_two_gibibytes(
    register_prefetch, packed_conversion, direct_layout, num_warps
):
    dim, stride = 128, 128 * 72
    last = (2**31 + stride - 1) // stride
    cache = torch.empty((last + 1, 128, 72), dtype=torch.uint8, device="cuda")
    cache[last, :, :64].fill_(0x22)
    cache[last, :, 64:].fill_(0x38)  # E4M3 scale 1, E2M1 key 1.
    query = torch.ones((1, 1, dim), dtype=torch.bfloat16, device="cuda")
    scores = torch.full((1, 1, 1), -torch.inf, device="cuda")
    table = torch.tensor([[last]], dtype=torch.int32, device="cuda")
    lens = torch.tensor([128], dtype=torch.int32, device="cuda")
    launch_gluon_msa_nvfp4_decode_scores_gfx950(
        query,
        cache,
        scores,
        table,
        lens,
        decode_query_len=1,
        scale=1.0,
        init_blocks=0,
        local_blocks=0,
        chunks=1,
        register_prefetch=register_prefetch,
        packed_conversion=packed_conversion,
        direct_layout=direct_layout,
        num_warps=num_warps,
    )
    torch.testing.assert_close(scores, torch.full_like(scores, 128.0), rtol=0, atol=0)
