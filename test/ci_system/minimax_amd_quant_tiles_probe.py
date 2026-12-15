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

"""Measure group-32 quantization tile occupancy for MiniMax projection inputs.

The kernel math is unchanged. Seven explicit launch configurations are compared
on reusable buffers with five alternating graph-timing rounds. This is a
single-GPU kernel measurement, not serving throughput. No runtime selection is
changed by this experiment.
"""

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
from tokenspeed_kernel_amd.ops.gfx950.quantization import (
    gluon_quantize_fp8_group32_ue8m0_gfx950 as kernel,
)

CONFIGS = [(16, 1), (32, 1), (32, 2), (64, 2), (64, 4), (128, 4), (256, 4)]
BASELINE = (256, 4)


def run_case(rows, k):
    torch.manual_seed(71)
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    groups = rows * (k // 32)
    outputs = {
        c: (
            torch.empty((rows, k), device="cuda", dtype=torch.float8_e4m3fn),
            torch.empty((rows, k // 32), device="cuda", dtype=torch.uint8),
        )
        for c in CONFIGS
    }

    def launch(config):
        tile, warps = config
        q, scales = outputs[config]
        kernel[((groups + tile - 1) // tile,)](
            x,
            q,
            scales,
            groups,
            K=k,
            X_STRIDE=x.stride(0),
            GROUPS_PER_CTA=tile,
            NUM_WARPS=warps,
            num_warps=warps,
        )

    for config in CONFIGS:
        launch(config)
    reference = outputs[BASELINE]
    for config, (q, scales) in outputs.items():
        assert torch.equal(q.view(torch.uint8), reference[0].view(torch.uint8)), config
        assert torch.equal(scales, reference[1]), config
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            for config in CONFIGS:
                launch(config)
    torch.cuda.current_stream().wait_stream(stream)
    for config in CONFIGS:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(64):
                launch(config)
        graphs[config] = graph
    samples = {c: [] for c in CONFIGS}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for repeat in range(5):
        for config in CONFIGS if repeat % 2 == 0 else CONFIGS[::-1]:
            graph = graphs[config]
            graph.replay()
            begin.record()
            for _ in range(10):
                graph.replay()
            end.record()
            end.synchronize()
            samples[config].append(begin.elapsed_time(end) * 1000 / 640)
    baseline = statistics.median(samples[BASELINE])
    return {
        "rows": rows,
        "k": k,
        "num_groups": groups,
        "baseline_us": baseline,
        "candidates": [
            {
                "groups_per_cta": tile,
                "warps": warps,
                "ctas": (groups + tile - 1) // tile,
                "median_us": statistics.median(samples[(tile, warps)]),
                "rounds_us": samples[(tile, warps)],
                "latency_reduction_percent": 100
                * (1 - statistics.median(samples[(tile, warps)]) / baseline),
            }
            for tile, warps in CONFIGS
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or "MI355" not in torch.cuda.get_device_name():
        raise RuntimeError("This performance probe requires MI355X")
    report = {
        "source_sha": os.environ["GITHUB_SHA"],
        "gpu": torch.cuda.get_device_name(),
        "compute_units": torch.cuda.get_device_properties(0).multi_processor_count,
        "scope": __doc__,
        "complete": False,
        "cases": [],
    }
    for k in (6144, 2048, 768):
        for rows in (1, 8, 32, 64, 128, 256, 2048, 8192):
            result = run_case(rows, k)
            report["cases"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
