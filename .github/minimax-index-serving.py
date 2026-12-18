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

"""Fresh MiniMax serving checks; no throughput benchmark or agentic replay."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = Path(
    "/models/models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/"
    "ce7f4df87d2e05262f5775f373dac4772f134041"
)
RESULTS = Path("/results")
BASE = "http://127.0.0.1:8080"


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def request(path, payload=None):
    req = urllib.request.Request(
        BASE + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def verify_checkpoint():
    report = []
    for directory in (MODEL, MODEL / "dspark"):
        config = json.loads((directory / "config.json").read_text())
        index = json.loads((directory / "model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        missing = [name for name in shards if not (directory / name).is_file()]
        empty = [
            name
            for name in shards
            if name not in missing and (directory / name).stat().st_size == 0
        ]
        row = {
            "path": str(directory),
            "architectures": config.get("architectures"),
            "shards": len(shards),
            "missing": missing,
            "empty": empty,
        }
        report.append(row)
        save(RESULTS / "checkpoint.json", report)
        print(json.dumps(row), flush=True)
        if not shards or missing or empty:
            raise RuntimeError(f"Incomplete checkpoint: {directory}")


def check_serving(tp, tokenizer):
    output = RESULTS / f"tp{tp}"
    output.mkdir()
    command = [
        "ts",
        "serve",
        str(MODEL),
        "--tokenizer",
        str(RESULTS / "tokenizer"),
        "--served-model-name",
        "minimax-m3.1-flash",
        "--trust-remote-code",
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--msa-index-cache-dtype",
        os.environ["INDEX_DTYPE"],
        "--attention-backend",
        "triton",
        "--moe-backend",
        "gluon",
        "--max-model-len",
        "12288",
        "--max-total-tokens",
        "65536",
        "--max-num-seqs",
        "8",
        "--chunked-prefill-size",
        "512",
        "--disable-prefill-graph",
        "--max-cudagraph-capture-size",
        "8",
        "--cudagraph-capture-sizes",
        "1",
        "2",
        "4",
        "8",
        "--enable-prefix-caching",
        "--disable-kvstore",
        "--sampling-backend",
        "greedy",
        "--enable-nan-detection",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
    ]
    save(output / "server-command.json", command)
    print(f"Starting fresh TP{tp} server", flush=True)
    with (output / "server.log").open("w") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 900
            while True:
                startup_log = (output / "server.log").read_text()
                if (
                    "Failed to read chat template file" in startup_log
                    or "tokenizer_load_failed" in startup_log
                ):
                    raise RuntimeError(
                        "Gateway tokenizer registration failed; see server.log"
                    )
                if server.poll() is not None:
                    raise RuntimeError(f"TP{tp} server exited: {server.returncode}")
                try:
                    with urllib.request.urlopen(BASE + "/readiness", timeout=3):
                        break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"TP{tp} startup exceeded 15 minutes")
                    print(f"TP{tp}: waiting for readiness", flush=True)
                    time.sleep(10)

            cases = [
                ("What is 1 + 1? Answer with only the digit.", "2"),
                (
                    "What is the capital of France? Answer with only the city name.",
                    "Paris",
                ),
            ]
            answers = []
            for prompt, expected in cases:
                response = request(
                    "/v1/chat/completions",
                    {
                        "model": "minimax-m3.1-flash",
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0,
                        "max_tokens": 128,
                        "chat_template_kwargs": {"reasoning_effort": "low"},
                    },
                )
                answers.append(response)
                save(output / "answers.json", answers)
                answer = response["choices"][0]["message"]["content"]
                final = answer.rsplit("</mm:think>", 1)[-1].strip().strip(".!\"'`")
                if final.casefold() != expected.casefold():
                    raise ValueError(
                        f"TP{tp}: expected {expected!r}, received {answer!r}"
                    )

            # Exceed the sparse index's top-k window and repeat the same prompt
            # to exercise both the new scorer and prefix-cache reuse.
            tokens = tokenizer.encode(
                "The observatory records the weather and stars every night. " * 1400,
                add_special_tokens=False,
            )[:8192]
            if len(tokens) != 8192:
                raise ValueError("Could not construct the 8K sparse-index prompt")
            completions = []
            for _ in range(2):
                response = request(
                    "/v1/completions",
                    {
                        "model": "minimax-m3.1-flash",
                        "prompt": tokens,
                        "temperature": 0,
                        "max_tokens": 32,
                        "ignore_eos": True,
                    },
                )
                completions.append(response)
                save(output / "prefix-reuse.json", completions)
                if response["usage"]["completion_tokens"] != 32:
                    raise ValueError("Incomplete prefix-cache check response")
            if (
                completions[0]["choices"][0]["text"]
                != completions[1]["choices"][0]["text"]
            ):
                raise ValueError("Greedy output changed with prefix-cache reuse")
            cached = completions[1]["usage"]["prompt_tokens_details"]["cached_tokens"]
            if cached <= 0:
                raise ValueError("Repeated prompt did not reuse cached prefix")
            log_text = (output / "server.log").read_text()
            selected = f"gluon_msa_{os.environ['INDEX_DTYPE']}_decode_scores_gfx950"
            if selected not in log_text:
                raise ValueError("No evidence that the Gluon index scorer was selected")
            report = {
                "tp": tp,
                "passed": True,
                "cached_tokens": cached,
                "selected_kernel": selected,
                "requests": 4,
            }
            save(output / "result.json", report)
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
            print((output / "server.log").read_text()[-10000:], flush=True)


def main():
    from transformers import AutoTokenizer

    verify_checkpoint()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    # Use the publisher's template from the exact checkpoint revision.
    template = (RESULTS / "chat_template.jinja").read_text()
    if (
        tokenizer.chat_template is not None
        and tokenizer.get_chat_template() != template
    ):
        raise ValueError(
            "Mounted tokenizer template differs from the pinned publisher asset"
        )
    tokenizer.chat_template = template
    if (
        not isinstance(template, str)
        or not template.strip()
        or not any(marker in template for marker in ("{%", "{{"))
    ):
        raise ValueError("Checkpoint tokenizer has no usable Jinja chat template")
    token_dir = RESULTS / "tokenizer"
    tokenizer.save_pretrained(token_dir)
    # SMG requires a materialized template; retain the checkpoint's exact text.
    (token_dir / "chat_template.jinja").write_text(template)
    probe = [{"role": "user", "content": "What is 1 + 1?"}]
    expected = tokenizer.apply_chat_template(
        probe, tokenize=True, add_generation_prompt=True
    )
    staged = AutoTokenizer.from_pretrained(token_dir, trust_remote_code=True)
    assert (
        staged.apply_chat_template(probe, tokenize=True, add_generation_prompt=True)
        == expected
    )
    save(
        RESULTS / "tokenizer-check.json",
        {"roundtrip_equal": True, "chat_template_bytes": len(template.encode())},
    )
    if sys.argv[1:] == ["--verify-only"]:
        return
    for tp in (4, 8):
        check_serving(tp, tokenizer)


if __name__ == "__main__":
    main()
