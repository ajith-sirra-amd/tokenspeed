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

"""Check long-context retrieval and cache reuse before agentic replay."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from test.ci_system.minimax_amd_smoke import request_json


def assemble_prompt(
    prefix: list[int],
    filler: list[int],
    needle: list[int],
    suffix: list[int],
    *,
    total_tokens: int,
    needle_fraction: float,
) -> list[int]:
    """Insert one needle into repeated filler with an exact total token budget."""
    available = total_tokens - len(prefix) - len(needle) - len(suffix)
    if available < 0 or not filler or not 0 <= needle_fraction <= 1:
        raise ValueError(
            "Invalid long-context prompt budget, filler, or needle position"
        )
    padding = (filler * ((available + len(filler) - 1) // len(filler)))[:available]
    split = int(available * needle_fraction)
    return prefix + padding[:split] + needle + padding[split:] + suffix


def check_retrieval(response: dict, *, expected: str, prompt_tokens: int) -> dict:
    """Require the exact passkey in the final answer and untruncated input usage."""
    usage = response["usage"]
    if (
        usage["prompt_tokens"] != prompt_tokens
        or not 0 < usage["completion_tokens"] <= 256
    ):
        raise ValueError("Long-context request did not preserve its token budget")
    answer = response["choices"][0]["text"].split("</mm:think>")[-1].strip()
    keys = re.findall(r"(?<![0-9])[0-9]{8}(?![0-9])", answer)
    if not keys or set(keys) != {expected}:
        raise ValueError(
            f"Long-context retrieval failed: expected {expected}, got {answer!r}"
        )
    return {"answer": answer, "usage": usage}


def validate_long_context(
    base: str, output: Path, model_path: Path, *, tp: int
) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    marker = "INSERT_THE_RECORDS_HERE"
    template = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": (
                    "Read these records. Exactly one record contains the secret passkey. "
                    "Remember its eight digits. The other records are irrelevant.\n"
                    + marker
                    + "\nWhat is the secret passkey? Answer with only its eight digits."
                ),
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    if template.count(marker) != 1:
        raise ValueError("Chat template did not preserve the unique record marker")
    before, after = template.split(marker)
    prefix = tokenizer.encode(before, add_special_tokens=False)
    suffix = tokenizer.encode(after, add_special_tokens=False)
    filler = tokenizer.encode(
        "The archive describes a quiet afternoon, cloudy skies, and routine observations.\n",
        add_special_tokens=False,
    )
    report = {
        "tp": tp,
        "scope": "Synthetic retrieval and prefix reuse; not agentic throughput or a full long-context accuracy evaluation",
        "checks": [],
    }

    def run(prompt: list[int], expected: str, position: float, *, repeat: bool) -> None:
        started = time.monotonic()
        response = request_json(
            f"{base}/v1/completions",
            {
                "model": "minimax-m3.1-flash",
                "prompt": prompt,
                "max_tokens": 256,
                "temperature": 0,
            },
            timeout=600,
        )
        row = {
            "input_tokens": len(prompt),
            "needle_fraction": position,
            "expected": expected,
            "repeat": repeat,
            "elapsed_seconds": time.monotonic() - started,
            "response": response,
        }
        report["checks"].append(row)
        (output / "long-context-results.json").write_text(json.dumps(report, indent=2))
        checked = check_retrieval(
            response, expected=expected, prompt_tokens=len(prompt)
        )
        if repeat:
            cached = (
                checked["usage"]
                .get("prompt_tokens_details", {})
                .get("cached_tokens", 0)
            )
            if cached / len(prompt) < 0.9:
                raise ValueError(
                    f"Repeated long prompt reused only {cached} of {len(prompt)} tokens"
                )
            row["prefix_cache_hit_percent"] = 100 * cached / len(prompt)
        row["passed"] = True
        (output / "long-context-results.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({k: v for k, v in row.items() if k != "response"}), flush=True)

    for size_index, size in enumerate((32768, 131072, 262144)):
        for position_index, fraction in enumerate((0.1, 0.5, 0.9)):
            expected = str(73421986 + size_index * 1337 + position_index * 7919)
            needle = tokenizer.encode(
                f"\nThe secret passkey is {expected}. This is the only passkey record.\n",
                add_special_tokens=False,
            )
            prompt = assemble_prompt(
                prefix,
                filler,
                needle,
                suffix,
                total_tokens=size,
                needle_fraction=fraction,
            )
            run(prompt, expected, fraction, repeat=False)
            if size == 262144 and fraction == 0.9:
                run(prompt, expected, fraction, repeat=True)
    report["passed"] = True
    (output / "long-context-results.json").write_text(json.dumps(report, indent=2))
