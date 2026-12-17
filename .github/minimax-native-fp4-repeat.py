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

"""Repeat native scorer timing with shared pages and matched partition counts."""

import importlib.util
import json
import statistics
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "native_bench", Path(__file__).with_name("minimax-native-fp4-bench.py")
)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def main():
    output = Path("/results")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "kind": "synthetic scorer repeat; not serving throughput or GSM8K",
        "cases": [],
    }
    for seed in (83, 199, 911):
        torch.manual_seed(seed)
        for length in (8192, 131072):
            for batch in (4, 16):
                width = 8
                pages = length // 128
                keys = torch.randn(
                    batch * pages, 128, 128, device="cuda", dtype=torch.bfloat16
                )
                table = torch.randperm(
                    batch * pages, device="cuda", dtype=torch.int32
                ).view(batch, pages)
                lengths = torch.full(
                    (batch,), length - 3, device="cuda", dtype=torch.int32
                )
                native = torch.empty(
                    (batch * pages * 128, 68), device="cuda", dtype=torch.uint8
                )
                bench.store_mxfp4(keys.reshape(-1, 128), native)
                native = native.view(-1, 128, 68)
                _, decoded = bench.quantize_reference(keys, "e2m1")
                payload, scales = bench.torch_quantize_fp4_kv(keys)
                nv = torch.cat((payload, scales), -1).contiguous()
                q = torch.randn(
                    batch * width, 1, 128, device="cuda", dtype=torch.bfloat16
                )
                buffers = {
                    name: torch.full(
                        (batch * width, 1, pages), -torch.inf, device="cuda"
                    )
                    for name in ("baseline", "e2m1", "e4m3")
                }
                for shared in (0.0, 0.7):
                    nshared = int(pages * shared)
                    if nshared:
                        table[:, :nshared] = (
                            table[0:1, :nshared].clone().expand(batch, -1)
                        )

                    def baseline():
                        bench.launch_gluon_msa_nvfp4_decode_scores_gfx950(
                            q,
                            nv,
                            buffers["baseline"],
                            table,
                            lengths,
                            decode_query_len=width,
                            scale=128**-0.5,
                            init_blocks=1,
                            local_blocks=1,
                            chunks=256,
                        )

                    def fp4():
                        bench.launch_native_scores(
                            q,
                            native,
                            buffers["e2m1"],
                            table,
                            lengths,
                            width=width,
                            chunks=256,
                            scale=128**-0.5,
                            query_format="e2m1",
                            initial=1,
                            local=1,
                        )

                    def fp8():
                        bench.launch_native_scores(
                            q,
                            native,
                            buffers["e4m3"],
                            table,
                            lengths,
                            width=width,
                            chunks=256,
                            scale=128**-0.5,
                            query_format="e4m3",
                            initial=1,
                            local=1,
                        )

                    funcs = {"baseline": baseline, "e2m1": fp4, "e4m3": fp8}
                    measurements = {name: [] for name in funcs}
                    for order in (
                        ("baseline", "e2m1", "e4m3"),
                        ("e4m3", "e2m1", "baseline"),
                        ("baseline", "e4m3", "e2m1"),
                    ):
                        for name in order:
                            measurements[name].append(bench.timing(funcs[name]))
                    full = bench.scores_reference(q, keys, table, lengths, width)
                    for fmt in ("e2m1", "e4m3"):
                        _, dq = bench.quantize_reference(q, fmt)
                        expected = bench.scores_reference(
                            dq, decoded, table, lengths, width
                        )
                        torch.testing.assert_close(
                            buffers[fmt], expected, atol=2e-3, rtol=2e-4
                        )
                        base_us = statistics.median(measurements["baseline"])
                        native_us = statistics.median(measurements[fmt])
                        row = {
                            "seed": seed,
                            "length": length,
                            "batch": batch,
                            "query_width": width,
                            "shared_prefix_fraction": nshared / pages,
                            "query_format": fmt,
                            "chunks": 256,
                            "baseline_us": base_us,
                            "native_us": native_us,
                            "speedup": base_us / native_us,
                            "timing_samples_us": measurements,
                            "top16_overlap_bf16": bench.overlap(buffers[fmt], full),
                            "baseline_top16_overlap_bf16": bench.overlap(
                                buffers["baseline"], full
                            ),
                        }
                        report["cases"].append(row)
                        print(json.dumps(row), flush=True)
                        (output / "repeat-results.json").write_text(
                            json.dumps(report, indent=2)
                        )
                del keys, decoded, native, nv, payload, scales
                torch.cuda.empty_cache()
    report["passed"] = True
    (output / "repeat-results.json").write_text(json.dumps(report, indent=2))
    print(
        "Repeated native FP4 scores passed quantized references with shared prefixes.",
        flush=True,
    )


if __name__ == "__main__":
    main()
