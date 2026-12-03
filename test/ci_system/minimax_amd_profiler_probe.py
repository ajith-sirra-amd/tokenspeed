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

"""Probe ROCm GPU tracing from a forward thread without loading a model."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--all-threads", type=int, choices=(0, 1), required=True)
    parser.add_argument("--registration", choices=("ts", "enabled"), required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() != 8:
        raise RuntimeError("Expected the reserved eight-GPU host")
    for rank in range(8):
        free, total = torch.cuda.mem_get_info(rank)
        if total - free >= 2 * 1024**3:
            raise RuntimeError(f"GPU {rank} is occupied; refusing the probe")
    report = {
        "torch": torch.__version__, "hip": torch.version.hip,
        "all_threads": bool(args.all_threads), "registration": args.registration,
        "environment": {key: os.environ.get(key) for key in (
            "HSA_TOOLS_DISABLE_REGISTER", "ROCPROFILER_REGISTER_ENABLED",
            "ROCP_TOOL_LIBRARIES", "KINETO_USE_ROCTRACER")},
        "supported_activities": sorted(str(x) for x in torch.profiler.supported_activities()),
    }
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn_like(a)
    def forward():
        for _ in range(20):
            torch.mm(a, b)
        torch.cuda.synchronize()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(forward).result()
        options = {}
        if args.all_threads:
            options["experimental_config"] = torch.profiler._ExperimentalConfig(profile_all_threads=True)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            **options,
        ) as profiler:
            pool.submit(forward).result()
    prefix = f"{args.registration}-allthreads{args.all_threads}"
    trace = args.output / f"{prefix}.trace.json"
    profiler.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    report["categories"] = dict(Counter(e.get("cat", "metadata") for e in events))
    report["gpu_kernels"] = sum(e.get("cat") == "kernel" for e in events)
    report["loaded_profiler_libraries"] = sorted({
        line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
        if any(name in line for name in ("rocprofiler", "roctracer", "libhsa-runtime"))
    })
    (args.output / f"{prefix}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
