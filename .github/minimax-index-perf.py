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

"""Matched fixed-length PR measurements; independent of agentic workloads."""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "http://127.0.0.1:8080"
MODEL = Path("/models/MiniMaxAI/MiniMax-M3.1-Flash")


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def select_arm(arm, output, source_root):
    """Replace only the differing Python files in this disposable container."""
    manifest = json.loads((source_root / "manifest.json").read_text())
    roots = {
        "python/tokenspeed/": "tokenspeed",
        "tokenspeed-kernel/python/tokenspeed_kernel/": "tokenspeed_kernel",
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/": "tokenspeed_kernel_amd",
    }
    packages = {
        prefix: Path(
            next(iter(importlib.util.find_spec(name).submodule_search_locations))
        )
        for prefix, name in roots.items()
    }
    # Kernel-test conftest prepends the image checkout to sys.path. Patch both
    # source roots so tests and the separately launched server execute one arm.
    checkout_packages = {prefix: Path("/workspace") / prefix for prefix in roots}
    source_roots = {"packages": packages}
    if all(path.is_dir() for path in checkout_packages.values()):
        source_roots["checkout"] = checkout_packages
    install_arm_roots(arm, output, source_root, source_roots, manifest)


def install_arm_roots(arm, output, source_root, source_roots, manifest):
    for packages in source_roots.values():
        install_arm_sources(arm, output, source_root, packages, manifest)
    save(
        output / "installed-roots.json",
        {
            name: {prefix: str(path) for prefix, path in packages.items()}
            for name, packages in source_roots.items()
        },
    )


def install_arm_sources(arm, output, source_root, packages, manifest):
    verified = {}
    for relative in manifest["files"]:
        prefix = next(p for p in packages if relative.startswith(p))
        destination = packages[prefix] / relative[len(prefix) :]
        source = source_root / arm / relative
        expected = manifest["arms"][arm]["hashes"][relative]
        if expected is None:
            destination.unlink(missing_ok=True)
        else:
            actual = hashlib.sha256(source.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Source digest mismatch: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        # Each server starts in a new process. Remove possibly stale bytecode.
        for cached in (destination.parent / "__pycache__").glob(
            destination.stem + ".*.pyc"
        ):
            cached.unlink()
        verified[relative] = expected
    record = {"arm": arm, "source": manifest["arms"][arm]["sha"], "files": verified}
    save(output / "source.json", record)
    print(json.dumps(record), flush=True)


def verify_model(output):
    records = []
    for directory in (MODEL, MODEL / "dspark"):
        config = json.loads((directory / "config.json").read_text())
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        if not shards or any(
            not (directory / name).is_file() or (directory / name).stat().st_size == 0
            for name in shards
        ):
            raise ValueError(f"Incomplete checkpoint: {directory}")
        records.append(
            {
                "path": str(directory),
                "config_sha256": hashlib.sha256(
                    (directory / "config.json").read_bytes()
                ).hexdigest(),
                "architectures": config.get("architectures"),
                "shards": len(shards),
                "weight_bytes": sum(
                    (directory / name).stat().st_size for name in shards
                ),
            }
        )
    save(output / "checkpoint.json", records)


def server_command(arm, steps):
    command = [
        "ts",
        "serve",
        str(MODEL),
        "--served-model-name",
        "minimax-m3.1-flash",
        "--trust-remote-code",
        "--tensor-parallel-size",
        "4",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--attention-backend",
        "triton",
        "--moe-backend",
        "gluon",
        "--draft-moe-backend",
        "gluon",
        "--max-model-len",
        "139264",
        "--gpu-memory-utilization",
        "0.85",
        "--max-num-seqs",
        "32",
        "--chunked-prefill-size",
        "32768",
        "--max-prefill-tokens",
        "32768",
        "--prefill-graph-max-tokens",
        "2048",
        "--prefill-graph-capture-token-sizes",
        "2048",
        "--max-cudagraph-capture-size",
        "32",
        "--cudagraph-capture-sizes",
        "1",
        "2",
        "4",
        "8",
        "16",
        "32",
        "--speculative-algorithm",
        "DSPARK",
        "--speculative-draft-model-path",
        str(MODEL / "dspark"),
        "--speculative-num-steps",
        str(steps),
        "--speculative-num-draft-tokens",
        str(steps + 1),
        "--speculative-eagle-topk",
        "1",
        "--sampling-backend",
        "greedy",
        "--speculative-rejection-sample-method",
        "synthetic",
        "--synthetic-acceptance-length",
        "4.04",
        "--enable-prefix-caching",
        "--disable-kvstore",
        "--enable-metrics",
        "--metrics-port",
        "8081",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]
    if arm != "main":
        command += ["--msa-index-cache-dtype", "nvfp4"]
    return command


def metrics(path):
    with urllib.request.urlopen(
        "http://127.0.0.1:8081/metrics", timeout=10
    ) as response:
        path.write_bytes(response.read())


def complete(tokens, output_tokens):
    payload = {
        "model": "minimax-m3.1-flash",
        "prompt": tokens,
        "temperature": 0,
        "max_tokens": output_tokens,
        "min_tokens": output_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    request = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = None
    usage = None
    done = False
    with urllib.request.urlopen(request, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            message = json.loads(data)
            if "error" in message:
                raise ValueError(message["error"])
            if first is None and any(
                choice.get("text") for choice in message.get("choices", [])
            ):
                first = time.monotonic()
            if message.get("usage") is not None:
                usage = message["usage"]
    end = time.monotonic()
    if not done or first is None or usage is None:
        raise ValueError("Incomplete completion stream")
    if (
        usage["prompt_tokens"] != len(tokens)
        or usage["completion_tokens"] != output_tokens
    ):
        raise ValueError(f"Incorrect token lengths: {usage}")
    return {
        "elapsed_s": end - start,
        "ttft_s": first - start,
        "tpot_s": (end - first) / max(1, output_tokens - 1),
        "usage": usage,
    }


def summarize(rows, elapsed):
    if not rows or elapsed <= 0:
        raise ValueError("Cannot summarize an empty or untimed wave")
    inputs = sum(r["usage"]["prompt_tokens"] for r in rows)
    outputs = sum(r["usage"]["completion_tokens"] for r in rows)
    cached = sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rows)
    return {
        "requests": len(rows),
        "elapsed_s": elapsed,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "input_tokens_per_second": inputs / elapsed,
        "output_tokens_per_second": outputs / elapsed,
        "output_tokens_per_second_per_gpu": outputs / elapsed / 4,
        "prefix_cache_hit_percent": 100 * cached / inputs,
        "mean_ttft_ms": statistics.mean(r["ttft_s"] for r in rows) * 1000,
        "mean_tpot_ms": statistics.mean(r["tpot_s"] for r in rows) * 1000,
    }


def wave(prompts, output_tokens):
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        rows = list(pool.map(lambda p: complete(p, output_tokens), prompts))
    return rows, summarize(rows, time.monotonic() - start)


def benchmark(output, tokenizer):
    allowed = sorted(
        set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    )
    report = {
        "complete": False,
        "tp": 4,
        "concurrencies": [4, 8, 16],
        "waves": 5,
        "output_tokens": 1024,
        "synthetic_acceptance_length": 4.04,
        "accuracy_evidence": False,
        "results": [],
    }
    for length, hit in (
        (8192, "70-percent-shared-prefix"),
        (131072, "fully-warm-decode"),
    ):
        rng = random.Random(20261217 + length)
        prefix_size = 5734 if length == 8192 else length - 1024
        prefix = rng.choices(allowed, k=prefix_size)
        prompts = [
            prefix + rng.choices(allowed, k=length - prefix_size) for _ in range(16)
        ]
        folder = output / f"isl{length}-{hit}"
        folder.mkdir()
        complete(prefix, 1)
        # Compile every measured batch shape before starting the timer.
        for concurrency in report["concurrencies"]:
            wave(prompts[:concurrency], 32)
        for concurrency in report["concurrencies"]:
            metrics(folder / f"c{concurrency}-before.txt")
            for repeat in range(report["waves"]):
                selected = (
                    prompts[:concurrency]
                    if length != 8192
                    else [
                        prefix + rng.choices(allowed, k=length - prefix_size)
                        for _ in range(concurrency)
                    ]
                )
                rows, result = wave(selected, report["output_tokens"])
                result.update(
                    input_length=length,
                    workload=hit,
                    concurrency=concurrency,
                    repeat=repeat,
                )
                save(folder / f"c{concurrency}-r{repeat}.json", rows)
                report["results"].append(result)
                save(output / "benchmark.json", report)
                print("FIXED_RESULT " + json.dumps(result), flush=True)
            metrics(folder / f"c{concurrency}-after.txt")
    report["complete"] = True
    save(output / "benchmark.json", report)


def sample_gpu(output, stop):
    with (output / "gpu-samples.jsonl").open("w") as log:
        while not stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "rocm-smi",
                        "--showuse",
                        "--showmemuse",
                        "--showpower",
                        "--showmeminfo",
                        "vram",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                record = {
                    "time": time.time(),
                    "returncode": result.returncode,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            except (OSError, subprocess.TimeoutExpired) as error:
                record = {"time": time.time(), "error": str(error)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            stop.wait(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm", choices=["main", "cache", "scorer", "prefill"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    select_arm(args.arm, args.output, Path("/arms"))
    if args.arm == "prefill":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-v",
                "tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py",
                f"--junitxml={args.output / 'prefill-kernels.xml'}",
            ],
            check=True,
            timeout=300,
        )
    verify_model(args.output)
    # Pinned performance setting, already validated for this checkpoint.
    command = server_command(args.arm, steps=7)
    save(args.output / "server-command.json", command)
    env = dict(os.environ, TOKENSPEED_KERNEL_VERBOSE="1")
    stop = threading.Event()
    sampler = threading.Thread(target=sample_gpu, args=(args.output, stop), daemon=True)
    sampler.start()
    with (args.output / "server.log").open("w") as log:
        server = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 900
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited with {server.returncode}")
                try:
                    with urllib.request.urlopen(BASE + "/readiness", timeout=3):
                        break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() > deadline:
                        raise TimeoutError("Server startup exceeded 15 minutes")
                    print(f"{args.arm}: waiting for server readiness", flush=True)
                    time.sleep(10)
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
            benchmark(args.output, tokenizer)
            text = (args.output / "server.log").read_text()
            if (
                args.arm in ("scorer", "prefill")
                and "gluon_msa_nvfp4_decode_scores_gfx950" not in text
            ):
                raise ValueError("Gluon scorer selection was not observed")
            if (
                args.arm not in ("scorer", "prefill")
                and "gluon_msa_nvfp4_decode_scores_gfx950" in text
            ):
                raise ValueError("Gluon scorer leaked into the control arm")
        finally:
            stop.set()
            sampler.join(timeout=12)
            if server.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)
            print((args.output / "server.log").read_text()[-18000:], flush=True)


if __name__ == "__main__":
    main()
