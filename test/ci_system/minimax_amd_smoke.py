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

"""Short target-only generation on a freshly started MiniMax MI350X server."""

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


def run_smoke(cache: Path, output: Path) -> None:
    snapshot = cache / f"models--{MODEL.replace('/', '--')}" / "snapshots" / REVISION
    checkpoint = verify_snapshot(snapshot)
    (output / "smoke-checkpoint.json").write_text(json.dumps(checkpoint, indent=2))
    command = [
        "ts",
        "serve",
        str(snapshot),
        "--served-model-name",
        "minimax-m3.1-flash",
        "--tensor-parallel-size",
        "8",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--attention-backend",
        "triton_attn",
        "--moe-backend",
        "aiter_mxfp8",
        "--max-model-len",
        "4096",
        "--max-total-tokens",
        "16384",
        "--max-num-seqs",
        "8",
        "--chunked-prefill-size",
        "512",
        "--enforce-eager",
        "--allow-reload-forward",
        "--enable-nan-detection",
        "--trust-remote-code",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]
    (output / "server-command.json").write_text(json.dumps(command, indent=2))
    started = time.monotonic()
    base = "http://127.0.0.1:8080"
    with (output / "server.log").open("w") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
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
                "validation": "target-only generation smoke; not an accuracy or throughput benchmark",
                "elapsed_seconds": time.monotonic() - started,
                "requests": results,
            }
            (output / "smoke-results.json").write_text(json.dumps(report, indent=2))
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
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_smoke(args.cache_dir, args.output)


if __name__ == "__main__":
    main()
