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

"""Short generation and path checks on a freshly started MiniMax AMD server."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from test.ci_system.minimax_amd_checkpoint import MODEL, REVISION, verify_snapshot


def attention_backend() -> str:
    """Resolve the bring-up backend before loading the full checkpoint."""
    from tokenspeed.runtime.layers.attention.registration import (
        validate_attention_backend_name,
    )

    backend = "triton"
    validate_attention_backend_name(backend, flag="--attention-backend")
    return backend


def request_json(url: str, payload: dict | None, *, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_completion(response: dict) -> str:
    """Require real generated text and token usage, retaining content for review."""
    text = response["choices"][0]["text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The server returned no generated text")
    usage = response["usage"]
    if usage["prompt_tokens"] <= 0 or usage["completion_tokens"] <= 0:
        raise ValueError("The server returned invalid token usage")
    return text


def check_chat_answer(response: dict, expected: str) -> str:
    """Require the requested short answer, retaining any visible reasoning."""
    text = response["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The chat response contains no answer")
    usage = response["usage"]
    if usage["prompt_tokens"] <= 0 or usage["completion_tokens"] <= 0:
        raise ValueError("The chat response has invalid token usage")
    answer = text.rsplit("</mm:think>", 1)[-1].strip().strip(".!\"'`").casefold()
    if answer != expected.casefold():
        raise ValueError(f"Expected chat answer {expected!r}, got {text!r}")
    return text


def execution_args(
    mode: str, *, prefill_graph_max_tokens: int, max_sequences: int
) -> list[str]:
    """Select eager, decode-only, or prefill-and-decode graph execution."""
    if max_sequences not in (32, 64, 128):
        raise ValueError("Validated graph capacities are 32, 64 and 128 sequences")
    if mode == "eager":
        return ["--enforce-eager"]
    if mode in ("decode_graph", "full_graph"):
        prefill = (
            ["--disable-prefill-graph"]
            if mode == "decode_graph"
            else [
                "--prefill-graph-max-tokens",
                str(prefill_graph_max_tokens),
                "--prefill-graph-capture-token-sizes",
                str(prefill_graph_max_tokens),
            ]
        )
        return [
            *prefill,
            "--max-cudagraph-capture-size",
            str(max_sequences),
            "--cudagraph-capture-sizes",
            *[
                str(size)
                for size in (1, 2, 4, 8, 16, 32, 64, 128)
                if size <= max_sequences
            ],
        ]
    raise ValueError(f"Unsupported execution mode: {mode}")


def scheduling_args(
    *, validation: str, prefill_chunk_size: int, server_settings: str
) -> tuple[list[str], int, int]:
    """Return scheduler flags, sequence capacity and independent graph limit."""
    if server_settings == "sa_c16":
        if validation not in ("agentic", "profile") or prefill_chunk_size != 32768:
            raise ValueError(
                "SA C16 settings require AgentX or profiling with prefill_chunk_size=32768"
            )
        return (
            [
                "--gpu-memory-utilization",
                "0.85",
                "--max-num-seqs",
                "32",
                "--chunked-prefill-size",
                "32768",
                "--max-prefill-tokens",
                "32768",
            ],
            32,
            2048,
        )
    if server_settings != "previous":
        raise ValueError(f"Unsupported server settings: {server_settings}")
    agentic = validation in ("agentic_paths", "agentic")
    max_sequences = 128 if agentic else (8 if validation == "smoke" else 64)
    return (
        [
            "--max-total-tokens",
            "2097152" if agentic else ("16384" if validation == "smoke" else "655360"),
            "--max-num-seqs",
            str(max_sequences),
            "--chunked-prefill-size",
            str(prefill_chunk_size),
            "--max-prefill-tokens",
            str(max(8192, prefill_chunk_size)),
        ],
        128 if agentic else 64,
        prefill_chunk_size,
    )


def speculative_settings(server_settings: str) -> tuple[int, float]:
    """Golden acceptance lengths include the target bonus token."""
    if server_settings == "sa_c16":
        return 7, 4.04
    if server_settings == "previous":
        return 3, 2.88
    raise ValueError(f"Unsupported server settings: {server_settings}")


def decoding_args(snapshot: Path, *, decoding: str, server_settings: str) -> list[str]:
    """Select real verification or the explicitly synthetic SA benchmark mode."""
    if decoding == "target":
        return []
    if decoding not in ("dspark", "dspark_sa"):
        raise ValueError(f"Unsupported decoding selection: {decoding}")
    steps, acceptance = speculative_settings(server_settings)
    draft = snapshot / "dspark"
    if not (draft / "config.json").is_file():
        raise ValueError(f"Missing bundled DSpark config: {draft}")
    return [
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-draft-model-path",
        str(draft),
        "--speculative-num-steps",
        str(steps),
        "--speculative-num-draft-tokens",
        str(steps + 1),
        "--speculative-eagle-topk",
        "1",
        "--sampling-backend",
        "triton" if decoding == "dspark_sa" else "greedy",
        *(
            [
                "--enable-speculative-sampling",
                "--speculative-rejection-sample-method",
                "synthetic",
                "--synthetic-acceptance-length",
                str(acceptance),
            ]
            if decoding == "dspark_sa"
            else []
        ),
    ]


def check_dspark_metrics(metrics: str, *, decoding: str, server_settings: str) -> dict:
    """Require observed draft/verify work and report actual accepted-token counts."""
    from test.ci_system.minimax_amd_paths import metric_sum

    if decoding not in ("dspark", "dspark_sa"):
        raise ValueError(f"Unsupported DSpark mode: {decoding}")

    steps, acceptance = speculative_settings(server_settings)
    rounds = metric_sum(metrics, "tokenspeed:spec_decode_num_drafts_total")
    drafted = metric_sum(metrics, "tokenspeed:spec_decode_num_draft_tokens_total")
    accepted = metric_sum(metrics, "tokenspeed:spec_decode_num_accepted_tokens_total")
    if rounds <= 0 or drafted <= 0 or accepted > drafted:
        raise ValueError("Invalid or inactive DSpark draft/verify counters")
    return {
        "verify_rounds": rounds,
        "drafted_tokens": drafted,
        "accepted_draft_tokens": accepted,
        "draft_acceptance_percent": 100 * accepted / drafted,
        "mean_accepted_length_including_bonus": 1 + accepted / rounds,
        "synthetic_acceptance": decoding == "dspark_sa",
        "configured_acceptance_length": acceptance if decoding == "dspark_sa" else None,
        "configured_draft_tokens": steps,
        "draft_sample_method": "probabilistic" if decoding == "dspark_sa" else "greedy",
        "scope": "Execution check; not target-output parity or accuracy validation",
    }


def run_smoke(
    cache: Path,
    output: Path,
    *,
    validation: str,
    decoding: str,
    execution_mode: str,
    prefill_chunk_size: int,
    benchmark_concurrencies: tuple[int, ...],
    tp: int,
    host_cache_io: str,
    index_cache_dtype: str,
    moe_backend: str,
    server_settings: str,
) -> None:
    if moe_backend not in ("aiter_mxfp8", "gluon"):
        raise ValueError(f"Unsupported MoE backend: {moe_backend}")
    if index_cache_dtype not in ("bfloat16", "nvfp4"):
        raise ValueError(f"Unsupported index cache dtype: {index_cache_dtype}")
    if decoding == "dspark_sa" and validation not in (
        "benchmark",
        "profile",
        "agentic",
    ):
        raise ValueError(
            "Synthetic acceptance is benchmark-only; use real acceptance for correctness"
        )
    if host_cache_io not in ("direct", "kernel"):
        raise ValueError(f"Unsupported host-cache IO: {host_cache_io}")
    if host_cache_io == "kernel" and validation not in ("agentic_paths", "agentic"):
        raise ValueError("Host-cache kernel IO requires an agentic validation phase")
    scheduling, max_sequences, graph_limit = scheduling_args(
        validation=validation,
        prefill_chunk_size=prefill_chunk_size,
        server_settings=server_settings,
    )
    if server_settings == "sa_c16" and (
        tp != 4
        or int(os.environ["MINIMAX_AGENTIC_CONCURRENCY"]) != 16
        or decoding != "dspark_sa"
        or execution_mode != "full_graph"
        or index_cache_dtype != "nvfp4"
        or moe_backend != "gluon"
    ):
        raise ValueError(
            "SA C16 requires TP4, C16, dspark_sa, full_graph, NVFP4 index and Gluon experts"
        )
    mounted_model = os.environ.get("MINIMAX_MODEL_PATH")
    snapshot = (
        Path(mounted_model)
        if mounted_model
        else cache / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION
    )
    checkpoint = verify_snapshot(
        snapshot, expected_revision=None if mounted_model else REVISION
    )
    (output / "smoke-checkpoint.json").write_text(json.dumps(checkpoint, indent=2))
    agentic_validation = validation in ("agentic_paths", "agentic")
    context_limit = {
        "smoke": 4096,
        "accuracy": 20480,
        "benchmark": 10240,
        "paths": 10240,
        "profile": 262144,
        "long_context": 524288,
        "agentic_paths": 1048576,
        "agentic": 1048576,
    }[validation]
    if server_settings == "sa_c16":
        context_limit = 1048576
    command = [
        "ts",
        "serve",
        str(snapshot),
        "--served-model-name",
        "minimax-m3.1-flash",
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--msa-index-cache-dtype",
        index_cache_dtype,
        "--attention-backend",
        attention_backend(),
        "--moe-backend",
        moe_backend,
        *(["--draft-moe-backend", "aiter_mxfp8"] if decoding != "target" else []),
        "--max-model-len",
        str(context_limit),
        *scheduling,
        *execution_args(
            execution_mode,
            prefill_graph_max_tokens=graph_limit,
            max_sequences=max_sequences,
        ),
        *decoding_args(snapshot, decoding=decoding, server_settings=server_settings),
        "--allow-reload-forward",
        "--enable-nan-detection",
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]
    if decoding in ("dspark", "dspark_sa") or validation in (
        "accuracy",
        "benchmark",
        "paths",
        "profile",
        "long_context",
        "agentic_paths",
        "agentic",
    ):
        command.extend(
            [
                "--enable-prefix-caching",
                *(
                    [
                        "--kvstore-ratio",
                        "4",
                        "--kvstore-io-backend",
                        host_cache_io,
                        "--kvstore-write-policy",
                        "write_through",
                    ]
                    if agentic_validation and server_settings != "sa_c16"
                    else ["--disable-kvstore"]
                ),
                "--enable-metrics",
                "--metrics-port",
                "8081",
            ]
        )
    if validation == "agentic_paths":
        command.append("--enable-async-logging")
    (output / "server-command.json").write_text(json.dumps(command, indent=2))
    started = time.monotonic()
    base = "http://127.0.0.1:8080"
    with (output / "server.log").open("w") as log:
        environment = dict(os.environ)
        environment["TOKENSPEED_KERNEL_VERBOSE"] = "1"
        if validation == "agentic_paths":
            environment["TOKENSPEED_CACHE_EVENT_LOG"] = "1"
            environment["TOKENSPEED_CACHE_EVENT_INSTANCE"] = f"minimax-{host_cache_io}"
        if validation in ("paths", "long_context", "agentic_paths"):
            # Match the upstream model-CI checks: no forward-path host syncs
            # or repeated JIT specialization after server startup.
            environment["TOKENSPEED_JIT_COMPILE_CHECK"] = "error"
            environment["TOKENSPEED_DATA_PLANE_SYNC_DEBUG"] = "error"
        if validation == "profile":
            environment["HSA_TOOLS_DISABLE_REGISTER"] = "0"
            environment["KINETO_LOG_LEVEL"] = "0"
            # The native Proton endpoint owns GPU collection in this experiment;
            # leave Torch/Kineto GPU collection off to avoid competing clients.
            environment["TOKENSPEED_KERNEL_PROFILE_DATA"] = "trace"
            environment["TOKENSPEED_KERNEL_PROFILE_BACKEND"] = "roctracer"
            environment["TOKENSPEED_KERNEL_PROFILE_OUTPUT_FORMAT"] = "chrome_trace"
        (output / "validation-environment.json").write_text(
            json.dumps(
                {
                    name: environment.get(name)
                    for name in (
                        "TOKENSPEED_KERNEL_VERBOSE",
                        "TOKENSPEED_JIT_COMPILE_CHECK",
                        "TOKENSPEED_DATA_PLANE_SYNC_DEBUG",
                        "AITER_FLYDSL_FORCE_REDUCE",
                        "DEBUG_HIP_DYNAMIC_QUEUES",
                        "DEBUG_HIP_IGNORE_STREAM_PRIORITY",
                        "HSA_TOOLS_DISABLE_REGISTER",
                        "KINETO_LOG_LEVEL",
                        "TOKENSPEED_KERNEL_PROFILE_DATA",
                        "TOKENSPEED_KERNEL_PROFILE_BACKEND",
                        "TOKENSPEED_KERNEL_PROFILE_OUTPUT_FORMAT",
                        "TOKENSPEED_CACHE_EVENT_LOG",
                        "TOKENSPEED_CACHE_EVENT_INSTANCE",
                    )
                },
                indent=2,
            )
        )
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=environment,
        )
        try:
            deadline = started + 900
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(
                        f"Server exited before readiness: {server.returncode}"
                    )
                try:
                    with urllib.request.urlopen(f"{base}/readiness", timeout=3):
                        break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(5)
            else:
                raise TimeoutError("Server readiness exceeded 15 minutes")

            def complete(prompt: str) -> dict:
                before = time.monotonic()
                response = request_json(
                    f"{base}/v1/completions",
                    {
                        "model": "minimax-m3.1-flash",
                        "prompt": prompt,
                        "max_tokens": 64,
                        "temperature": 0,
                    },
                    timeout=180,
                )
                print(json.dumps({"prompt": prompt, "response": response}), flush=True)
                check_completion(response)
                return {
                    "prompt": prompt,
                    "elapsed_seconds": time.monotonic() - before,
                    "response": response,
                }

            results = [complete("The capital of France is")]
            with ThreadPoolExecutor(max_workers=2) as pool:
                results.extend(
                    pool.map(
                        complete,
                        ["One plus one equals", "A short explanation of gravity:"],
                    )
                )
            report = {
                "validation": f"{decoding} generation smoke; not an accuracy or throughput benchmark",
                "elapsed_seconds": time.monotonic() - started,
                "requests": results,
            }
            (output / "smoke-results.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
            chat_cases = [
                (
                    "What is the capital of France? Answer with only the city name.",
                    "Paris",
                ),
                ("What is 1 + 1? Answer with only the digit.", "2"),
                ("Which planet do humans live on? Answer with only its name.", "Earth"),
            ]

            def chat(case: tuple[str, str]) -> dict:
                prompt, expected = case
                before = time.monotonic()
                response = request_json(
                    f"{base}/v1/chat/completions",
                    {
                        "model": "minimax-m3.1-flash",
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 128,
                        "temperature": 0,
                        "chat_template_kwargs": {"reasoning_effort": "low"},
                    },
                    timeout=180,
                )
                result = {
                    "prompt": prompt,
                    "expected": expected,
                    "elapsed_seconds": time.monotonic() - before,
                    "response": response,
                }
                print(json.dumps(result), flush=True)
                return result

            with ThreadPoolExecutor(max_workers=2) as pool:
                chat_results = list(pool.map(chat, chat_cases))
            # Retain wrong answers before failing the gate; token generation
            # alone must not promote garbled output to an accuracy run.
            (output / "chat-results.json").write_text(
                json.dumps(chat_results, indent=2)
            )
            for result in chat_results:
                if decoding == "dspark_sa":
                    check_completion(
                        {
                            "choices": [
                                {
                                    "text": result["response"]["choices"][0]["message"][
                                        "content"
                                    ]
                                }
                            ],
                            "usage": result["response"]["usage"],
                        }
                    )
                else:
                    check_chat_answer(result["response"], result["expected"])
            if validation == "benchmark":
                from test.ci_system.minimax_amd_benchmark import benchmark_server

                benchmark_server(
                    base,
                    output,
                    snapshot,
                    hardware=os.environ["MINIMAX_HARDWARE"],
                    concurrencies=benchmark_concurrencies,
                    execution_mode=execution_mode,
                    tp=tp,
                )
            if validation == "paths":
                from test.ci_system.minimax_amd_paths import validate_server_paths

                validate_server_paths(
                    base, output, snapshot, tp=tp, execution_mode=execution_mode
                )
            if validation == "long_context":
                from test.ci_system.minimax_amd_long_context import (
                    validate_long_context,
                )

                validate_long_context(base, output, snapshot, tp=tp)
            if validation == "agentic_paths":
                from test.ci_system.minimax_amd_agentic_paths import (
                    validate_agentic_paths,
                )

                validate_agentic_paths(base, output, snapshot, tp=tp)
            if validation == "agentic":
                from test.ci_system.minimax_amd_agentx import run_agentic

                run_agentic(
                    base,
                    output,
                    snapshot,
                    tp=tp,
                    concurrency=int(os.environ["MINIMAX_AGENTIC_CONCURRENCY"]),
                )
            if validation == "profile":
                from test.ci_system.minimax_amd_profile import profile_server

                profile_server(
                    base,
                    output,
                    snapshot,
                    hardware=os.environ["MINIMAX_HARDWARE"],
                    tp=tp,
                    concurrency=int(os.environ["MINIMAX_AGENTIC_CONCURRENCY"]),
                    prefill_chunk_size=prefill_chunk_size,
                )
            if validation == "accuracy":
                from test.ci_system.minimax_amd_accuracy import evaluate

                evaluate(base, output)
            if decoding in ("dspark", "dspark_sa"):
                # The metrics relay flushes asynchronously after request retirement.
                time.sleep(3)
                with urllib.request.urlopen(
                    "http://127.0.0.1:8081/metrics", timeout=10
                ) as response:
                    metrics = response.read().decode()
                (output / "dspark-metrics.txt").write_text(metrics)
                report = check_dspark_metrics(
                    metrics, decoding=decoding, server_settings=server_settings
                )
                (output / "dspark-results.json").write_text(
                    json.dumps(report, indent=2)
                )
                print(json.dumps(report), flush=True)
        finally:
            if server.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--server-settings", choices=("previous", "sa_c16"), required=True
    )
    parser.add_argument(
        "--moe-backend", choices=("aiter_mxfp8", "gluon"), required=True
    )
    parser.add_argument(
        "--index-cache-dtype", choices=("bfloat16", "nvfp4"), required=True
    )
    parser.add_argument(
        "--decoding", choices=("target", "dspark", "dspark_sa"), required=True
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host-cache-io", choices=("direct", "kernel"), required=True)
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        choices=(512, 1024, 2048, 4096, 8192, 32768),
        required=True,
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, choices=(4, 8), required=True
    )
    parser.add_argument(
        "--execution-mode",
        choices=("eager", "decode_graph", "full_graph"),
        required=True,
    )
    from test.ci_system.minimax_amd_benchmark import parse_concurrencies

    parser.add_argument(
        "--benchmark-concurrencies", type=parse_concurrencies, required=True
    )
    parser.add_argument(
        "--validation",
        choices=(
            "smoke",
            "accuracy",
            "benchmark",
            "paths",
            "profile",
            "long_context",
            "agentic_paths",
            "agentic",
        ),
        required=True,
    )
    args = parser.parse_args()
    run_smoke(
        args.cache_dir,
        args.output,
        validation=args.validation,
        decoding=args.decoding,
        execution_mode=args.execution_mode,
        prefill_chunk_size=args.prefill_chunk_size,
        benchmark_concurrencies=args.benchmark_concurrencies,
        tp=args.tensor_parallel_size,
        host_cache_io=args.host_cache_io,
        index_cache_dtype=args.index_cache_dtype,
        moe_backend=args.moe_backend,
        server_settings=args.server_settings,
    )


if __name__ == "__main__":
    main()
