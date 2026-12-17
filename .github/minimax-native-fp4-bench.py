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

"""Bounded native MXFP4 scorer experiment; synthetic kernel data, not model accuracy."""

import json
import time
from pathlib import Path

import torch
from tokenspeed_kernel._triton import triton
from tokenspeed_kernel.numerics.torch.kvcache import torch_quantize_fp4_kv
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.indexer import (
    launch_gluon_msa_nvfp4_decode_scores_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.mxfp4 import (
    launch_native_scores,
    launch_nvfp4_fp8_scores,
    store_mxfp4,
)


def quantize_reference(x, fmt):
    grouped = x.reshape(-1, 4, 32)
    bits = (grouped.view(torch.int16).to(torch.int32) & 0x7FFF).amax(-1) << 16
    exponent = (((bits + 0x200000) & 0x7F800000) >> 23) - (2 if fmt == "e2m1" else 8)
    exponent = exponent.clamp(0, 254).to(torch.uint8)
    scale = torch.exp2(exponent.float() - 127)
    normalized = grouped.float() / scale[..., None]
    if fmt == "e4m3":
        decoded = (
            normalized.clamp(-448, 448).to(torch.float8_e4m3fn).float()
            * scale[..., None]
        )
        return None, decoded.reshape(x.shape).bfloat16()
    a = normalized.abs().clamp_max(6)
    code = sum(
        t.to(torch.uint8)
        for t in (a > 0.25, a >= 0.75, a > 1.25, a >= 1.75, a > 2.5, a >= 3.5, a > 5)
    )
    code = (code | (torch.signbit(normalized).to(torch.uint8) << 3)).reshape(-1, 128)
    packed = torch.cat((code[:, ::2] | (code[:, 1::2] << 4), exponent), -1)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device)
    decoded = levels[(code & 7).long()] * torch.where((code & 8) != 0, -1.0, 1.0)
    decoded = decoded.reshape(-1, 4, 32) * scale[..., None]
    return packed, decoded.reshape(x.shape).bfloat16()


def scores_reference(query, keys, table, lengths, width):
    batch, pages = table.shape
    heads = query.shape[1]
    q = query.float().reshape(batch, width * heads, 128)
    k = keys[table.long()].float().reshape(batch, pages * 128, 128)
    logits = torch.bmm(q, k.transpose(1, 2)).reshape(
        batch, width, heads, pages, 128
    ) * (128**-0.5)
    visible = (
        lengths[:, None] - width + torch.arange(width, device="cuda")[None, :] + 1
    ).clamp_min(0)
    position = torch.arange(pages * 128, device="cuda").view(pages, 128)
    logits.masked_fill_(
        position[None, None, None, :, :] >= visible[:, :, None, None, None], -torch.inf
    )
    scores = logits.amax(-1)
    blocks = (visible + 127) // 128
    ids = torch.arange(pages, device="cuda")[None, None, :]
    forced = (ids < blocks[:, :, None]) & ((ids == 0) | (ids == blocks[:, :, None] - 1))
    return scores.masked_fill(forced[:, :, None, :], torch.inf).reshape(
        batch * width, heads, pages
    )


def overlap(a, b):
    top = min(16, a.shape[-1])
    ia, ib = a.topk(top).indices, b.topk(top).indices
    return (ia[..., :, None] == ib[..., None, :]).any(-1).float().mean().item()


def timing(fn):
    fn()
    torch.cuda.synchronize()
    return triton.testing.do_bench_cudagraph(fn, rep=80) * 1000


def main():
    output = Path("/results")
    assert torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(83)
    report = {
        "device": torch.cuda.get_device_name(0),
        "kind": "synthetic kernel microbenchmark; not end-to-end or model accuracy",
        "cases": [],
    }
    started = time.monotonic()
    # Include both ordinary decode and eight-token speculative verification.
    for length in (8192, 131072):
        for batch in (1, 4, 16):
            pages = (length + 127) // 128
            keys = torch.randn(
                batch * pages, 128, 128, device="cuda", dtype=torch.bfloat16
            )
            table = torch.randperm(
                batch * pages, device="cuda", dtype=torch.int32
            ).view(batch, pages)
            lengths = torch.full((batch,), length - 3, device="cuda", dtype=torch.int32)
            native = torch.empty(
                (batch * pages * 128, 68), device="cuda", dtype=torch.uint8
            )
            store_mxfp4(keys.reshape(-1, 128), native)
            want_packed, decoded = quantize_reference(keys, "e2m1")
            torch.testing.assert_close(native, want_packed, rtol=0, atol=0)
            del want_packed
            native = native.view(-1, 128, 68)
            payload, scales = torch_quantize_fp4_kv(keys)
            nv = torch.cat((payload, scales), -1).contiguous()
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
                device="cuda",
            )
            nv_values = torch.stack(
                (lut[(payload & 15).long()], lut[(payload >> 4).long()]), -1
            ).flatten(-2)
            nv_decoded = (
                (
                    nv_values
                    * scales.contiguous()
                    .view(torch.float8_e4m3fn)
                    .float()
                    .repeat_interleave(16, -1)
                )
                .to(torch.float8_e4m3fn)
                .bfloat16()
            )
            del payload, scales
            for width in (1, 8):
                q = torch.randn(
                    batch * width, 1, 128, device="cuda", dtype=torch.bfloat16
                )
                baseline = torch.full(
                    (batch * width, 1, pages), -torch.inf, device="cuda"
                )

                def baseline_fn():
                    launch_gluon_msa_nvfp4_decode_scores_gfx950(
                        q,
                        nv,
                        baseline,
                        table,
                        lengths,
                        decode_query_len=width,
                        scale=128**-0.5,
                        init_blocks=1,
                        local_blocks=1,
                        chunks=256,
                    )

                baseline_us = timing(baseline_fn)
                full = scores_reference(q, keys, table, lengths, width)
                for chunks in (64, 256):
                    scores = torch.full_like(baseline, -torch.inf)

                    def nv_fp8_fn():
                        launch_nvfp4_fp8_scores(
                            q, nv, scores, table, lengths, width=width, chunks=chunks
                        )

                    fp8_us = timing(nv_fp8_fn)
                    expected = scores_reference(
                        q.to(torch.float8_e4m3fn).bfloat16(),
                        nv_decoded,
                        table,
                        lengths,
                        width,
                    )
                    torch.testing.assert_close(scores, expected, atol=2e-3, rtol=2e-4)
                    row = {
                        "length": length,
                        "batch": batch,
                        "query_width": width,
                        "query_format": "e4m3_nvfp4_cache",
                        "chunks": chunks,
                        "baseline_us": baseline_us,
                        "native_us": fp8_us,
                        "speedup": baseline_us / fp8_us,
                        "top16_overlap_nvfp4": overlap(scores, baseline),
                        "top16_overlap_bf16": overlap(scores, full),
                        "baseline_top16_overlap_bf16": overlap(baseline, full),
                    }
                    report["cases"].append(row)
                    (output / "results.json").write_text(json.dumps(report, indent=2))
                    print(json.dumps(row), flush=True)
                for fmt in ("e2m1", "e4m3"):
                    _, dq = quantize_reference(q, fmt)
                    expected = scores_reference(dq, decoded, table, lengths, width)
                    for chunks in (64, 256):
                        scores = torch.full_like(baseline, -torch.inf)

                        def native_fn():
                            launch_native_scores(
                                q,
                                native,
                                scores,
                                table,
                                lengths,
                                width=width,
                                chunks=chunks,
                                scale=128**-0.5,
                                query_format=fmt,
                                initial=1,
                                local=1,
                            )

                        native_us = timing(native_fn)
                        torch.testing.assert_close(
                            scores, expected, atol=2e-3, rtol=2e-4
                        )
                        # Graph replay must consume changed live lengths.
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            native_fn()
                        lengths.sub_(128)
                        scores.fill_(-torch.inf)
                        graph.replay()
                        torch.testing.assert_close(
                            scores,
                            scores_reference(dq, decoded, table, lengths, width),
                            atol=2e-3,
                            rtol=2e-4,
                        )
                        lengths.add_(128)
                        native_fn()
                        row = {
                            "length": length,
                            "batch": batch,
                            "query_width": width,
                            "query_format": fmt,
                            "chunks": chunks,
                            "baseline_us": baseline_us,
                            "native_us": native_us,
                            "speedup": baseline_us / native_us,
                            "top16_overlap_nvfp4": overlap(scores, baseline),
                            "top16_overlap_bf16": overlap(scores, full),
                            "baseline_top16_overlap_bf16": overlap(baseline, full),
                        }
                        report["cases"].append(row)
                        (output / "results.json").write_text(
                            json.dumps(report, indent=2)
                        )
                        print(json.dumps(row), flush=True)
            del keys, decoded, native, nv, nv_decoded
            torch.cuda.empty_cache()
    report["elapsed_s"] = time.monotonic() - started
    report["passed"] = True
    (output / "results.json").write_text(json.dumps(report, indent=2))
    print(
        "Native FP4 correctness, changed-length graph replay, and timing completed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
