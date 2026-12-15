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

"""Distinguish ROCm copy submission cost from profiler instrumentation cost."""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODES = ("plain_tools_off", "plain_tools_on", "cpu", "proton", "cpu_proton")


def child(mode, output):
    import torch

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("This diagnostic requires an AMD GPU")
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    shapes = [(16, torch.int32), (96, torch.int64), (16 * 8193, torch.int32)]
    cases = []
    for size, dtype in shapes:
        host = torch.arange(size, dtype=dtype, pin_memory=True)
        device = host.to("cuda")
        cases.extend(
            [
                (f"h2d_{size}_{dtype}", torch.empty_like(device), host),
                (f"d2d_{size}_{dtype}", torch.empty_like(device), device),
                (
                    f"d2h_{size}_{dtype}",
                    torch.empty(size, dtype=dtype, pin_memory=True),
                    device,
                ),
            ]
        )
    for _, dst, src in cases:
        for _ in range(10):
            dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    cpu = None
    if mode in ("cpu", "cpu_proton"):
        cpu = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=True,
            with_stack=False,
        )
        cpu.start()
    proton = mode in ("proton", "cpu_proton")
    if proton:
        from tokenspeed_kernel.profiling import (
            ProfilingConfig,
            start_profiling,
            stop_profiling,
        )

        session = start_profiling(
            ProfilingConfig(
                output=str(output.with_suffix(".proton")),
                data="trace",
                backend="roctracer",
                output_format="chrome_trace",
            )
        )
        if session is None:
            raise RuntimeError("Proton did not start")
    rows = []
    try:
        for name, dst, src in cases:
            host_times = []
            ready_times = []
            for _ in range(50):
                torch.cuda.synchronize()
                before = time.perf_counter_ns()
                dst.copy_(src, non_blocking=True)
                submitted = time.perf_counter_ns()
                torch.cuda.synchronize()
                ready = time.perf_counter_ns()
                host_times.append((submitted - before) / 1000)
                ready_times.append((ready - before) / 1000)
            rows.append(
                dict(
                    name=name,
                    bytes=dst.numel() * dst.element_size(),
                    host_submission_median_us=statistics.median(host_times),
                    until_ready_median_us=statistics.median(ready_times),
                    host_submission_samples_us=host_times,
                )
            )
        # Contiguous copies can use SDMA alone. Include one untimed kernel so
        # trace exporters that require a device event can finalize the capture.
        cases[0][1].add_(0)
        torch.cuda.synchronize()
    finally:
        if proton:
            stop_profiling()
        if cpu is not None:
            cpu.stop()
            cpu.export_chrome_trace(str(output.with_suffix(".cpu.json")))
    for _, dst, src in cases:
        if not torch.equal(dst.cpu(), src.cpu()):
            raise AssertionError("Copy diagnostic changed tensor values")
    result = dict(
        mode=mode,
        hsa_tools_disable_register=os.environ["HSA_TOOLS_DISABLE_REGISTER"],
        gpu=torch.cuda.get_device_name(0),
        rows=rows,
        scope="Single-process isolated copy submission and completion. This diagnoses instrumentation overhead; it does not reproduce multi-rank contention or establish serving speed.",
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                mode=mode,
                rows=[
                    {k: v for k, v in row.items() if not k.endswith("samples_us")}
                    for row in rows
                ],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.mode:
        child(args.mode, args.output)
        return
    records = []
    for mode in MODES:
        environment = dict(os.environ)
        environment.pop("HIP_VISIBLE_DEVICES", None)
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        environment["HSA_TOOLS_DISABLE_REGISTER"] = (
            "1" if mode == "plain_tools_off" else "0"
        )
        path = args.output.with_name(f"copy-{mode}.json")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "test.ci_system.minimax_amd_copy_probe",
                "--output",
                str(path),
                "--mode",
                mode,
            ],
            env=environment,
            check=True,
            timeout=120,
        )
        records.append(json.loads(path.read_text()))
        args.output.write_text(json.dumps(dict(modes=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
