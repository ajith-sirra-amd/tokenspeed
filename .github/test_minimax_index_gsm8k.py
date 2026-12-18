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

"""Reject misleading full-dataset accuracy evidence before publishing results."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "gsm8k_audit", Path(__file__).with_name("minimax-index-gsm8k-audit.py")
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def dataset(correct):
    reviews = [
        {
            "index": i,
            "sample_score": {
                "score": {
                    "status": "success",
                    "value": {"accuracy": int(i < correct)},
                    "prediction": "answer",
                }
            },
        }
        for i in range(1319)
    ]
    predictions = [
        {
            "index": i,
            "model_output": {
                "error": None,
                "choices": [{"message": {"content": "answer"}}],
            },
        }
        for i in range(1319)
    ]
    report = {
        "num": 1319,
        "metrics": [
            {
                "identity": {"name": "accuracy"},
                "num": 1319,
                "score": round(correct / 1319, 4),
            }
        ],
    }
    return reviews, predictions, report


def test_recounts_full_set_and_does_not_round_up_to_threshold():
    passed = audit.audit(*dataset(1254))
    assert passed["passed"]
    assert passed["accuracy"] == 1254 / 1319
    assert not audit.audit(*dataset(1253))["passed"]


def test_evalscope_reasoning_and_text_blocks_are_counted():
    reviews, predictions, report = dataset(1278)
    predictions[0]["model_output"]["choices"][0]["message"]["content"] = [
        {"type": "reasoning", "reasoning": "Compute the answer."},
        {"type": "text", "text": "Answer: 187"},
    ]
    assert audit.audit(reviews, predictions, report)["correct"] == 1278


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "text", "text": " "}],
        [{"type": "reasoning", "reasoning": "No answer"}],
    ],
)
def test_missing_final_text_is_rejected(content):
    reviews, predictions, report = dataset(1278)
    predictions[0]["model_output"]["choices"][0]["message"]["content"] = content
    with pytest.raises(ValueError, match="Empty model prediction"):
        audit.audit(reviews, predictions, report)


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "error", "score"])
def test_incomplete_or_inconsistent_evidence_is_rejected(corruption):
    reviews, predictions, report = dataset(1280)
    if corruption == "missing":
        reviews.pop()
    elif corruption == "duplicate":
        predictions[-1]["index"] = predictions[0]["index"]
    elif corruption == "error":
        predictions[-1]["model_output"]["error"] = "request timeout"
    else:
        report["metrics"][0]["score"] = 1.0
    with pytest.raises(ValueError):
        audit.audit(reviews, predictions, report)
