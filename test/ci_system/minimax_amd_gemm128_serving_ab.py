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

"""Unprofiled long-context decode comparison through forward reload.

Identical fully warmed prompts isolate the M128 projection settings in a TP4 model.
This is synthetic acceptance performance evidence, not accuracy or AgentX TPS.
"""

from __future__ import annotations

import json
import random
import re
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
from test.ci_system.minimax_amd_benchmark import cache_counters, cache_hit_percent
from test.ci_system.minimax_amd_profile import read_completion_stream, runtime_inventory


def summarize_wave(rows: list[dict], *, wave_start: float, all_ready: float) -> dict:
    """Report request timing, rejecting windows without a common decode overlap."""
    if not rows or all_ready <= wave_start:
        raise ValueError("A wave must have requests and a positive ready interval")
    for row in rows:
        if not wave_start <= row["started"] < row["first_token"] <= all_ready:
            raise ValueError("Invalid first-token ordering")
        if row["completed"] <= all_ready:
            raise ValueError("A request finished before the common decode window")
    end = max(row["completed"] for row in rows)
    return {
        "requests": len(rows),
        "wave_seconds": end - wave_start,
        "all_ready_after_seconds": all_ready - wave_start,
        "common_decode_tail_seconds": end - all_ready,
        "median_request_seconds": statistics.median(
            row["completed"] - row["started"] for row in rows
        ),
        "median_ttft_seconds": statistics.median(
            row["first_token"] - row["started"] for row in rows
        ),
        "fixed_wave_output_tokens_per_second": sum(
            row["response"]["usage"]["completion_tokens"] for row in rows
        )
        / (end - wave_start),
    }


def numa_page_counts(maps: str) -> dict[str, int]:
    """Sum resident host pages per NUMA node, without recording addresses."""
    totals = {}
    for node, pages in re.findall(r"\bN(\d+)=(\d+)\b", maps):
        totals[node] = totals.get(node, 0) + int(pages)
    return totals


def host_placement() -> dict:
    """Read placement outside timed waves; no per-forward instrumentation."""
    workers = runtime_inventory()
    for worker in workers:
        proc = Path("/proc") / str(worker["pid"])
        try:
            worker["host_placement"] = {
                key: value.strip()
                for line in (proc / "status").read_text().splitlines()
                for key, _, value in [line.partition(":")]
                if key in ("Cpus_allowed_list", "Mems_allowed_list", "Threads", "VmLck")
            }
            worker["numa_pages"] = numa_page_counts((proc / "numa_maps").read_text())
        except (FileNotFoundError, PermissionError) as exc:
            worker["placement_unavailable"] = type(exc).__name__
    devices = []
    for device in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        entry = {"pci_device": device.resolve().name}
        for name in ("numa_node", "local_cpulist"):
            try:
                entry[name] = (device / name).read_text().strip()
            except (FileNotFoundError, PermissionError) as exc:
                entry[name] = type(exc).__name__
        devices.append(entry)
    return {"workers": workers, "devices": devices}


def run_gemm128_serving_ab(
    base: str, output: Path, model_path: Path, *, tp: int
) -> None:
    from test.ci_system.minimax_amd_smoke import request_json

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    allowed = sorted(
        set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids)
    )
    rng = random.Random(42)
    prefix = rng.choices(allowed, k=131072)
    prompts = [prefix + rng.choices(allowed, k=1024) for _ in range(16)]
    output_tokens = 1024
    report = dict(
        scope=__doc__,
        tp=tp,
        input_tokens=132096,
        output_tokens=output_tokens,
        concurrencies=[4, 8, 16],
        rounds=5,
        complete=False,
        results=[],
    )
    # Reload the tracked registry module. The AMD package is outside the
    # runtime source tracker, so asking reload-forward for its decoder alone
    # would not reload that source. This experiment changes only its table,
    # then recaptures all graphs through the supported registry entrypoint.
    facade = (
        Path(__file__).resolve().parents[2]
        / "tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py"
    )
    original = facade.read_text()
    shapes = ((2560, 6144), (6144, 2048), (1536, 6144))
    configs = (
        (64, 64, 128, 2, 4, 2, 2, 8),
        (64, 64, 128, 2, 4, 2, 2, 8),
        (64, 64, 128, 2, 4, 2, 4, 8),
    )

    def phase_source(candidate):
        mutations = "\n".join(
            (
                f"    _table[{shape!r}][128] = {config!r}"
                if candidate
                else f"    _table[{shape!r}].pop(128, None)"
            )
            for shape, config in zip(shapes, configs)
        )
        return original + (
            "\n\ndef _minimax_m128_ab_configure():\n"
            "    import json\n"
            "    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import "
            "_UE8M0_DECODE_CONFIGS as _table, _choose_config\n"
            + mutations
            + "\n    print('MINIMAX_M128_AB ' + json.dumps({"
            + f"'candidate': {candidate!r}, "
            + "'rank': torch.distributed.get_rank(), "
            + f"'configs': [_choose_config(128, n, k, False) for n, k in {shapes!r}]"
            + "}), flush=True)\n"
            + "_minimax_m128_ab_configure()\n"
        )

    (output / "gemm128-ab-runtime.json").write_text(
        json.dumps(host_placement(), indent=2)
    )

    def save():
        (output / "gemm128-serving-ab.json").write_text(json.dumps(report, indent=2))

    def payload(prompt, tokens):
        return dict(
            model="minimax-m3.1-flash",
            prompt=prompt,
            temperature=0,
            max_tokens=tokens,
            min_tokens=tokens,
            ignore_eos=True,
        )

    def complete(prompt, tokens):
        response = request_json(
            f"{base}/v1/completions", payload(prompt, tokens), timeout=120
        )
        if (
            response["usage"]["prompt_tokens"] != len(prompt)
            or response["usage"]["completion_tokens"] != tokens
        ):
            raise ValueError("Warmup did not preserve token lengths")
        return response["usage"]

    def metrics(destination):
        with urllib.request.urlopen(
            "http://127.0.0.1:8081/metrics", timeout=15
        ) as response:
            text = response.read().decode()
        destination.write_text(text)
        return cache_counters(text)

    try:
        for phase in ("baseline_before", "candidate", "baseline_after"):
            directory = output / phase
            directory.mkdir()
            facade.write_text(phase_source(phase == "candidate"))
            command = [
                "ts",
                "reload-forward",
                "--url",
                base,
                "--mode",
                "wait",
                "--timeout",
                "120",
                "--modules",
                "tokenspeed_kernel.ops.gemm.gluon",
            ]
            (directory / "reload-command.json").write_text(
                json.dumps(command, indent=2)
            )
            (directory / "gemm-facade.py").write_text(facade.read_text())
            with (directory / "reload.log").open("w") as log:
                subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=600,
                )
            complete(prefix, 1)
            with ThreadPoolExecutor(max_workers=16) as pool:
                list(pool.map(lambda prompt: complete(prompt, 16), prompts))
            time.sleep(2)
            before = metrics(directory / "metrics-before.txt")
            for concurrency in report["concurrencies"]:
                for repeat in range(report["rounds"]):
                    first_tokens = Queue()

                    def stream(prompt):
                        started = time.monotonic()
                        first_at = None

                        def first_token():
                            nonlocal first_at
                            first_at = time.monotonic()
                            first_tokens.put(None)

                        request = urllib.request.Request(
                            f"{base}/v1/completions",
                            data=json.dumps(
                                {
                                    **payload(prompt, output_tokens),
                                    "stream": True,
                                    "stream_options": {"include_usage": True},
                                }
                            ).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        try:
                            with urllib.request.urlopen(
                                request, timeout=120
                            ) as response:
                                result = read_completion_stream(
                                    response, first_token=first_token
                                )
                            if (
                                result["usage"]["prompt_tokens"] != len(prompt)
                                or result["usage"]["completion_tokens"] != output_tokens
                            ):
                                raise ValueError(
                                    "Measured request changed token lengths"
                                )
                            return dict(
                                started=started,
                                first_token=first_at,
                                completed=time.monotonic(),
                                response=result,
                            )
                        except Exception as exc:
                            if first_at is None:
                                first_tokens.put(exc)
                            raise

                    wave_start = time.monotonic()
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futures = [
                            pool.submit(stream, prompt)
                            for prompt in prompts[:concurrency]
                        ]
                        for _ in range(concurrency):
                            error = first_tokens.get(timeout=120)
                            if error is not None:
                                raise RuntimeError(
                                    "Request failed before decode overlap"
                                ) from error
                        all_ready = time.monotonic()
                        rows = [future.result() for future in futures]
                    (directory / f"c{concurrency}-r{repeat}.json").write_text(
                        json.dumps(rows, indent=2)
                    )
                    result = dict(
                        phase=phase,
                        concurrency=concurrency,
                        repeat=repeat,
                        **summarize_wave(
                            rows, wave_start=wave_start, all_ready=all_ready
                        ),
                    )
                    report["results"].append(result)
                    save()
                    print(json.dumps(result), flush=True)
            time.sleep(2)
            after = metrics(directory / "metrics-after.txt")
            report.setdefault("prefix_cache_hit_percent", {})[phase] = (
                cache_hit_percent(before, after)
            )
            save()
    finally:
        # Restore the checkout even if the run fails. The owner stops this
        # experimental server before returning from the enclosing validation.
        facade.write_text(original)
    report["complete"] = True
    save()
