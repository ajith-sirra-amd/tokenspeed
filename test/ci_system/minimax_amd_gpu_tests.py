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

"""Validate existing MiniMax building blocks on otherwise idle gfx950 GPUs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from test.ci_system.minimax_amd_host_admission import read_admission

import torch

ROOT = Path("tokenspeed-kernel/test")
SUITES = [
    ("routing", ["ops/moe/test_minimax_biased_grouped_topk.py"]),
    (
        "msa-bf16",
        ["ops/test_attention_msa.py", "-k", "prefill_and_decode or qlen4"],
    ),
    (
        "msa-fp8",
        ["ops/test_attention_msa.py", "-k", "fp8_kv or sparse_kernels_skip"],
    ),
    ("mxfp8-gemm", ["amd/gfx950/ops/gemm/test_gluon_mxfp8_gfx950.py"]),
    ("mxfp8-decode", ["amd/gfx950/ops/gemm/test_gluon_mxfp8_decode_gfx950.py"]),
    ("mxfp8-skinny", ["amd/gfx950/ops/gemm/test_mxfp8_skinny_gfx950.py"]),
    (
        "mxfp8-quant",
        ["amd/gfx950/ops/moe/test_gluon_mxfp_quantize_gfx950.py", "-k", "mxfp8"],
    ),
    ("fp8-block", ["ops/test_fp8_quantization_block.py"]),
]


def wait_for_devices(
    output: Path, *, timeout_seconds: int, required_devices: int, resident_bytes: int
) -> list[int]:
    """Poll existing allocations without stopping or resetting another workload."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        devices = []
        eligible = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "arch": properties.gcnArchName,
                    "free_bytes": free,
                    "total_bytes": total,
                }
            )
            if (
                properties.gcnArchName.startswith("gfx950")
                and total - free < resident_bytes + 2 * 1024**3
            ):
                eligible.append(index)
        output.joinpath("gpu-inventory.json").write_text(
            json.dumps(devices, indent=2) + "\n"
        )
        record = {"time": time.time(), "devices": devices, "eligible": eligible}
        with output.joinpath("gpu-availability.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if len(eligible) >= required_devices:
            return eligible
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Need {required_devices} idle gfx950 GPUs before the wait deadline"
            )
        print(
            f"Waiting for {required_devices} free gfx950 GPUs; {remaining:.0f}s remain",
            flush=True,
        )
        time.sleep(min(120, remaining))


def run_lane(device: int, suites: list, output: Path) -> list[dict]:
    results = []
    for name, args in suites:
        environment = dict(os.environ)
        environment.update(
            ROCR_VISIBLE_DEVICES=str(device),
            HIP_VISIBLE_DEVICES="0",
            CUDA_VISIBLE_DEVICES="0",
            TRITON_CACHE_DIR=f"{os.environ['TRITON_CACHE_DIR']}/gpu-{device}",
        )
        report = output / f"{name}.xml"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "--tb=short",
            "-o",
            f"cache_dir=/tmp/pytest-{device}",
            f"--junitxml={report}",
            str(ROOT / args[0]),
            *args[1:],
        ]
        print(f"GPU {device}: starting {name}", flush=True)
        try:
            with (output / f"{name}.log").open("w") as log:
                process = subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                    check=False,
                )
            result = {"suite": name, "gpu": device, "returncode": process.returncode}
        except subprocess.TimeoutExpired:
            result = {"suite": name, "gpu": device, "returncode": 124}
        passed = 0
        if report.is_file():
            passed = sum(
                1
                for case in ET.parse(report).iter("testcase")
                if not any(
                    case.find(tag) is not None
                    for tag in ("skipped", "error", "failure")
                )
            )
        result["passed"] = passed
        result["success"] = result["returncode"] == 0 and passed > 0
        (output / f"{name}-status.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        if not result["success"]:
            print((output / f"{name}.log").read_text()[-6000:], flush=True)
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--idle-wait-seconds", type=int, required=True)
    parser.add_argument(
        "--phase",
        choices=(
            "prepare",
            "kernels",
            "conversion",
            "experts",
            "runtime",
            "smoke",
            "accuracy",
            "benchmark",
            "paths",
            "profile",
            "long_context",
            "agentic_paths",
            "agentic",
            "gemm_check",
            "gemm_tune",
            "index_check",
        ),
        required=True,
    )
    args = parser.parse_args()
    if args.idle_wait_seconds < 0:
        parser.error("--idle-wait-seconds must be nonnegative")
    if args.phase in (
        "experts",
        "smoke",
        "accuracy",
        "benchmark",
        "paths",
        "profile",
        "long_context",
        "agentic_paths",
        "agentic",
    ):
        spec = importlib.util.find_spec("aiter")
        if spec is None or spec.origin is None:
            raise RuntimeError("The expert phase requires an installed AITER package")
        package = Path(spec.origin).parent
        for relative in (
            "fused_moe.py",
            "ops/shuffle.py",
            "ops/flydsl/moe_common.py",
            "ops/flydsl/moe_kernels.py",
        ):
            shutil.copyfile(
                package / relative,
                args.output / f"aiter-{relative.replace('/', '-')}",
            )
    admission = read_admission(
        args.output / "host-gpu-admission.json",
        source_sha=os.environ["GITHUB_SHA"],
        now=time.time(),
    )
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("ROCm PyTorch with visible AMD GPUs is required")
    if torch.cuda.device_count() != admission["device_count"]:
        raise RuntimeError("Host and container GPU visibility differ")
    eligible = wait_for_devices(
        args.output,
        timeout_seconds=args.idle_wait_seconds,
        resident_bytes=admission["resident_bytes"],
        required_devices=(
            8
            if args.phase
            in (
                "smoke",
                "accuracy",
                "benchmark",
                "paths",
                "profile",
                "long_context",
                "agentic_paths",
                "agentic",
            )
            else 1
        ),
    )
    if args.phase == "index_check":
        environment = dict(os.environ)
        environment.update(
            ROCR_VISIBLE_DEVICES=str(eligible[0]),
            HIP_VISIBLE_DEVICES="0",
            CUDA_VISIBLE_DEVICES="0",
        )
        with (args.output / "gluon-index-check.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "amd/ops/attention/test_gluon_msa_nvfp4_indexer.py",
                    "--junitxml=" + str(args.output / "gluon-index-check.xml"),
                ],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
            suites = ET.parse(args.output / "gluon-index-check.xml").getroot()
            if (
                sum(
                    int(s.attrib.get("tests", 0)) - int(s.attrib.get("skipped", 0))
                    for s in suites.iter("testsuite")
                )
                < 14
            ):
                raise RuntimeError(
                    "The Gluon index probe requires all 14 GPU tests to execute"
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "test.ci_system.minimax_amd_gluon_index_probe",
                    "--output",
                    str(args.output / "gluon-index-probe.json"),
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1200,
            )
        return
    if args.phase in ("gemm_check", "gemm_tune"):
        mode = "check" if args.phase == "gemm_check" else "tune"
        environment = dict(os.environ)
        environment.update(
            ROCR_VISIBLE_DEVICES=str(eligible[0]),
            HIP_VISIBLE_DEVICES="0",
            CUDA_VISIBLE_DEVICES="0",
        )
        results = run_lane(
            eligible[0],
            [
                (
                    "mxfp8-decode",
                    ["amd/gfx950/ops/gemm/test_gluon_mxfp8_decode_gfx950.py"],
                )
            ],
            args.output,
        )
        (args.output / "kernel-results.json").write_text(json.dumps(results, indent=2))
        if not all(result["success"] for result in results):
            raise RuntimeError("Decode GEMM correctness must pass before timing")
        with (args.output / "gemm-probe.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "test.ci_system.minimax_amd_gemm_probe",
                    "--tp",
                    os.environ["MINIMAX_TP"],
                    "--mode",
                    mode,
                    "--rotation-mib",
                    "512",
                    "--rounds",
                    "5",
                    "--rows",
                    "64",
                    "128",
                    "--output",
                    str(args.output / "gemm-results.json"),
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=1800,
            )
        return
    if args.phase in (
        "smoke",
        "accuracy",
        "benchmark",
        "paths",
        "profile",
        "long_context",
        "agentic_paths",
        "agentic",
    ):
        from test.ci_system.minimax_amd_smoke import attention_backend

        print(f"Validated attention backend: {attention_backend()}", flush=True)
    suites = (
        [("expert-conversion", ["ops/test_nvfp4_to_mxfp8.py"])]
        if args.phase == "conversion"
        else SUITES
    )
    if args.phase in (
        "experts",
        "smoke",
        "accuracy",
        "benchmark",
        "paths",
        "profile",
        "long_context",
        "agentic_paths",
        "agentic",
    ):
        expert_test = "amd/gfx950/ops/moe/test_aiter_minimax_mxfp8.py"
        suites = [
            (
                f"expert-{scale}-{shape}",
                [f"{expert_test}::test_experts_match_mxfp8_reference[{scale}-{shape}]"],
            )
            for scale in ("low", "high")
            for shape in ("small_decode", "small_prefill", "tp4", "tp8")
        ]
        suites += [
            (
                "expert-lifecycle",
                [expert_test, "-k", "not test_experts_match_mxfp8_reference"],
            ),
            SUITES[6],
            ("expert-conversion", ["ops/test_nvfp4_to_mxfp8.py"]),
        ]
    if args.phase in (
        "runtime",
        "smoke",
        "accuracy",
        "benchmark",
        "paths",
        "profile",
        "long_context",
        "agentic_paths",
        "agentic",
    ):
        model_suites = [
            (
                "runtime-model",
                [str(Path("test/runtime/models/test_minimax_m3.py").resolve())],
            ),
            (
                "runtime-index-projection",
                [
                    str(
                        Path(
                            "test/runtime/test_minimax_m3_fused_qkv_indexer.py"
                        ).resolve()
                    )
                ],
            ),
        ]
        suites = model_suites if args.phase == "runtime" else suites + model_suites
    if (
        args.phase == "agentic_paths"
        and os.environ["MINIMAX_HOST_CACHE_IO"] == "kernel"
    ):
        # Require the explicit Triton path: a successful DMA fallback does not
        # validate the transport used by the kernel-IO serving experiment.
        suites += [
            (
                "host-triton-round-trip",
                [
                    "ops/test_host_cache_transfer.py::test_round_trip_with_distinct_device_and_shared_host_packing[triton]"
                ],
            ),
            (
                "host-triton-packed-fields",
                [
                    "ops/test_host_cache_transfer.py::test_geometry_block_transfer_is_byte_exact_for_packed_multigroup_fields"
                ],
            ),
            (
                "host-triton-graph",
                [
                    "ops/test_host_cache_transfer_words.py",
                    "-k",
                    "mixed_field_alignment and not h2d-True",
                ],
            ),
            (
                "host-triton-compile-reuse",
                [
                    "ops/test_host_cache_transfer_words.py::test_each_layers_transfer_reuses_one_binary"
                ],
            ),
        ]
    if args.phase in ("paths", "benchmark", "accuracy"):
        # Both kernel changes must pass their direct regressions before the
        # combined implementation reaches full-model serving checks.
        suites += [
            (
                "msa-serving",
                ["ops/test_attention_msa.py", "-k", "prefill_and_decode or qlen4"],
            ),
            (
                "decode-gemm",
                ["amd/gfx950/ops/gemm/test_gluon_mxfp8_decode_gfx950.py"],
            ),
        ]
    if os.environ["MINIMAX_DECODING"] == "dspark_sa":
        sampling_suites = [
            (
                "synthetic-sampling",
                [
                    str(
                        Path(
                            "test/runtime/sampling/test_triton_synthetic_acceptance.py"
                        ).resolve()
                    )
                ],
            ),
            (
                "sampling-config",
                [str(Path("test/runtime/test_speculative_sampling_args.py").resolve())],
            ),
            (
                "sampling-real-regression",
                [
                    str(
                        Path(
                            "test/runtime/sampling/test_triton_dense_draft_verify.py"
                        ).resolve()
                    )
                ],
            ),
        ]
        suites = (
            sampling_suites if args.phase == "kernels" else suites + sampling_suites
        )
    if os.environ["MINIMAX_INDEX_CACHE_DTYPE"] == "nvfp4":
        fp4_suites = [
            (
                "gluon-nvfp4-index",
                ["amd/ops/attention/test_gluon_msa_nvfp4_indexer.py"],
            ),
            (
                "nvfp4-index",
                [
                    "ops/test_msa_nvfp4_index.py",
                    str(ROOT / "amd/gfx950/ops/moe/test_gluon_mxfp4_a4w4_gfx950.py"),
                    str(
                        ROOT
                        / "amd/gfx950/ops/moe/test_gluon_router_sigmoid_topk_gfx950.py"
                    ),
                    str(ROOT / "ops/attention/test_qsa_sparse_attention_fp4.py")
                    + "::test_fp4_single_slot_attention_returns_the_decoded_value_bytes",
                    str(ROOT / "ops/attention/test_qsa_sparse_attention_fp4.py")
                    + "::test_fp4_sparse_attention_matches_reference[inline-12-1-3]",
                    str(ROOT / "ops/attention/test_qsa_sparse_attention_fp4.py")
                    + "::test_fp4_sparse_attention_matches_reference[separate-12-1-600]",
                ],
            ),
            (
                "quark-loader",
                [str(Path("test/runtime/test_mxfp4_config.py").resolve())],
            ),
            (
                "nvfp4-cache-layout",
                [
                    str(Path("test/runtime/models/test_minimax_m3.py").resolve()),
                    "-k",
                    "msa",
                ],
            ),
        ]
        suites = (
            fp4_suites
            if args.phase == "kernels" and os.environ["MINIMAX_DECODING"] != "dspark_sa"
            else suites + fp4_suites
        )
    lanes = [suites[i :: len(eligible)] for i in range(len(eligible))]
    with ThreadPoolExecutor(max_workers=len(eligible)) as pool:
        futures = [
            pool.submit(run_lane, device, suites, args.output)
            for device, suites in zip(eligible, lanes)
            if suites
        ]
        results = [result for future in futures for result in future.result()]
    args.output.joinpath("kernel-results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    if not all(result["success"] for result in results):
        raise SystemExit(1)
    if args.phase == "kernels" and os.environ["MINIMAX_INDEX_CACHE_DTYPE"] == "nvfp4":
        environment = dict(
            os.environ,
            ROCR_VISIBLE_DEVICES=str(eligible[0]),
            HIP_VISIBLE_DEVICES="0",
            CUDA_VISIBLE_DEVICES="0",
        )
        with (args.output / "fp4-index-probe.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "test.ci_system.minimax_amd_fp4_index_probe",
                    "--output",
                    str(args.output / "fp4-index-probe.json"),
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=600,
            )
    if args.phase in (
        "smoke",
        "accuracy",
        "benchmark",
        "paths",
        "profile",
        "long_context",
        "agentic_paths",
        "agentic",
    ):
        # Long workloads retain detailed files and emit bounded progress themselves.
        # Let those observations reach Actions while the long replay runs.
        with (
            nullcontext()
            if args.phase in ("agentic", "long_context")
            else (args.output / "smoke.log").open("w")
        ) as log:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "test.ci_system.minimax_amd_smoke",
                    "--server-settings",
                    os.environ["MINIMAX_SERVER_SETTINGS"],
                    "--moe-backend",
                    os.environ["MINIMAX_MOE_BACKEND"],
                    "--index-cache-dtype",
                    os.environ["MINIMAX_INDEX_CACHE_DTYPE"],
                    "--decoding",
                    os.environ["MINIMAX_DECODING"],
                    "--validation",
                    args.phase,
                    "--execution-mode",
                    os.environ["MINIMAX_EXECUTION_MODE"],
                    "--prefill-chunk-size",
                    os.environ["MINIMAX_PREFILL_CHUNK_SIZE"],
                    "--host-cache-io",
                    os.environ["MINIMAX_HOST_CACHE_IO"],
                    "--tensor-parallel-size",
                    os.environ["MINIMAX_TP"],
                    "--benchmark-concurrencies",
                    os.environ["MINIMAX_BENCHMARK_CONCURRENCIES"],
                    "--cache-dir",
                    os.environ["HF_HUB_CACHE"],
                    "--output",
                    str(args.output),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=(
                    10200
                    if args.phase == "agentic"
                    else (
                        6600
                        if args.phase
                        in ("accuracy", "benchmark", "agentic_paths", "agentic")
                        else (
                            3300
                            if args.phase
                            in ("paths", "profile", "long_context", "agentic_paths")
                            else 1500
                        )
                    )
                ),
            )


if __name__ == "__main__":
    main()
