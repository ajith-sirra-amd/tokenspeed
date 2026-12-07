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

"""Validate million-token retrieval and host-prefix reuse before agentic replay."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path
from test.ci_system.minimax_amd_benchmark import cache_counters, cache_hit_percent
from test.ci_system.minimax_amd_long_context import assemble_prompt, check_retrieval
from test.ci_system.minimax_amd_paths import inflight_requests
from test.ci_system.minimax_amd_smoke import (
    AGENTIC_DEVICE_TOKENS,
    AGENTIC_HOST_TOKENS,
    request_json,
)

INPUT_TOKENS = 1_000_000


def archive_fractions(*, device_tokens: int, input_tokens: int) -> tuple[float, ...]:
    """Plan enough distinct archives to evict at least 75% of the first one.

    This is an LRU footprint estimate; observed counter deltas must still
    establish actual Host reuse. Repeat the three needle positions as needed.
    """
    if input_tokens <= 0 or device_tokens < input_tokens:
        raise ValueError("The device pool must fit a positive-length archive")
    minimum_eviction = (3 * input_tokens + 3) // 4
    count = (device_tokens + minimum_eviction + input_tokens - 1) // input_tokens
    return tuple((0.1, 0.5, 0.9)[index % 3] for index in range(count))


def check_host_reuse(before: dict, after: dict) -> dict:
    """Require substantial host hits, not just a still-resident device prefix."""
    total_percent = cache_hit_percent(before, after)
    admitted = after["prompt"] - before["prompt"]
    host_percent = 100 * (after["host_hit"] - before["host_hit"]) / admitted
    if total_percent < 90 or host_percent < 75:
        raise ValueError(
            f"Insufficient host reuse: total={total_percent:.2f}%, host={host_percent:.2f}%"
        )
    return {"total_hit_percent": total_percent, "host_hit_percent": host_percent}


def validate_agentic_paths(
    base: str, output: Path, model_path: Path, *, tp: int
) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    filler = tokenizer.encode(
        "The archive contains routine weather observations and ordinary records.\n",
        add_special_tokens=False,
    )
    fractions = archive_fractions(
        device_tokens=AGENTIC_DEVICE_TOKENS, input_tokens=INPUT_TOKENS
    )
    report = {
        "tp": tp,
        "input_tokens": INPUT_TOKENS,
        "device_tokens": AGENTIC_DEVICE_TOKENS,
        "requested_host_tokens": AGENTIC_HOST_TOKENS,
        "scope": "Million-token retrieval and host-cache reuse; not agentic throughput or exhaustive long-context accuracy",
        "checks": [],
        "passed": False,
    }
    prompts = []
    expected_keys = []
    for index, fraction in enumerate(fractions):
        key = str(73421986 + 7919 * index)
        marker = "INSERT_THE_RECORDS_HERE"
        template = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": f"Archive group {index}. Read these records and remember the only secret passkey.\n{marker}\nWhat is the secret passkey? Answer with only its eight digits.",
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        if template.count(marker) != 1:
            raise ValueError("Chat template did not preserve the record marker")
        before, after = template.split(marker)
        needle = tokenizer.encode(
            f"\nThe secret passkey is {key}. This is the only passkey record.\n",
            add_special_tokens=False,
        )
        prompt = assemble_prompt(
            tokenizer.encode(before, add_special_tokens=False),
            filler,
            needle,
            tokenizer.encode(after, add_special_tokens=False),
            total_tokens=INPUT_TOKENS,
            needle_fraction=fraction,
        )
        prompts.append(prompt)
        expected_keys.append(key)
    # Unique early prefixes exceed the selected device pool; observed metrics
    # below prove that the repeat really restores Host data.
    for first in range(len(prompts)):
        for second in range(first + 1, len(prompts)):
            if prompts[first][:256] == prompts[second][:256]:
                raise ValueError("Archives must diverge in their first 256 tokens")

    def metrics_when_idle() -> tuple[str, dict]:
        deadline = time.monotonic() + 60
        while True:
            with urllib.request.urlopen(
                "http://127.0.0.1:8081/metrics", timeout=10
            ) as response:
                text = response.read().decode()
            if inflight_requests(text) == 0:
                return text, cache_counters(text)
            if time.monotonic() >= deadline:
                raise TimeoutError("Long requests did not retire")
            time.sleep(1)

    def run(index: int, *, repeat: bool) -> None:
        started = time.monotonic()
        response = request_json(
            f"{base}/v1/completions",
            {
                "model": "minimax-m3.1-flash",
                "prompt": prompts[index],
                "max_tokens": 256,
                "temperature": 0,
            },
            timeout=1200,
        )
        row = {
            "archive": index,
            "needle_fraction": fractions[index],
            "repeat": repeat,
            "elapsed_seconds": time.monotonic() - started,
            "response": response,
            "passed": False,
        }
        report["checks"].append(row)
        (output / "agentic-path-results.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        check_retrieval(
            response, expected=expected_keys[index], prompt_tokens=INPUT_TOKENS
        )
        row["passed"] = True
        (output / "agentic-path-results.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps({k: v for k, v in row.items() if k != "response"}), flush=True)

    for index in range(len(prompts)):
        run(index, repeat=False)
        metrics_when_idle()
    before_text, before = metrics_when_idle()
    (output / "host-reuse-before.metrics").write_text(before_text)
    run(0, repeat=True)
    after_text, after = metrics_when_idle()
    (output / "host-reuse-after.metrics").write_text(after_text)
    report["host_reuse"] = check_host_reuse(before, after)
    report["passed"] = True
    (output / "agentic-path-results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
