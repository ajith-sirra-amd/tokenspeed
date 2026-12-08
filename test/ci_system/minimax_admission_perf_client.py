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

"""Fork-only fixed-length check of the public hardware-admission change."""

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


def config(path):
    task = yaml.safe_load(
        Path(
            "test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml"
        ).read_text()
    )
    task["name"] = "perf-minimax-admission-fixed-length"
    task["type"] = "perf"
    task["triggers"] = ["manual"]
    task.pop("eval")
    task.pop("score_threshold")
    task["perf"] = {
        "command": "python3 test/ci_system/minimax_admission_perf_client.py run"
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(task, sort_keys=False))


def run():
    output = Path("/results")
    snapshot = (
        Path(os.environ["HF_HUB_CACHE"])
        / "models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/ce7f4df87d2e05262f5775f373dac4772f134041"
    )
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(snapshot)
    common = [
        "/tmp/evalscope-perf/bin/evalscope",
        "perf",
        "--model",
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "--url",
        "http://127.0.0.1:8000/v1/completions",
        "--api",
        "openai",
        "--dataset",
        "random",
        "--tokenizer-path",
        str(snapshot),
        "--tokenize-prompt",
        "--prefix-length",
        "5734",
        "--seed",
        "42",
        "--stream",
        "--temperature",
        "0",
        "--extra-args",
        '{"ignore_eos": true}',
        "--connect-timeout",
        "10",
        "--read-timeout",
        "300",
        "--total-timeout",
        "900",
        "--no-test-connection",
        "--no-timestamp",
    ]
    rows = []
    for name, concurrency, count, suffix, length in [
        ("warmup", 1, 1, 0, 1),
        ("c8", 8, 64, 2458, 1024),
        ("c64", 64, 256, 2458, 1024),
    ]:
        directory = output / name
        command = common + [
            "--parallel",
            str(concurrency),
            "--number",
            str(count),
            "--min-prompt-length",
            str(suffix),
            "--max-prompt-length",
            str(suffix),
            "--min-tokens",
            str(length),
            "--max-tokens",
            str(length),
            "--dataset-offset",
            str(concurrency * 10000 if suffix else 0),
            "--outputs-dir",
            str(directory),
        ]
        (output / f"{name}-command.json").write_text(json.dumps(command, indent=2))
        print(f"Fixed-length {name}: C{concurrency}, {count} requests", flush=True)
        with (output / f"{name}.log").open("w") as log:
            subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200
            )
        paths = list(directory.rglob("benchmark_summary.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected one client summary for {name}: {paths}")
        result = json.loads(paths[0].read_text())
        if result["Success Requests"] != count or result["Failed Requests"] != 0:
            raise ValueError(f"Incomplete fixed-length run: {result}")
        if (
            result["Avg Input Tokens"] != 5734 + suffix
            or result["Avg Output Tokens"] != length
        ):
            raise ValueError(f"Unexpected token lengths: {result}")
        if suffix:
            rows.append(result)
            print(json.dumps(result), flush=True)
    (output / "benchmark-summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "config":
        config(sys.argv[2])
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("Expected config or run")
