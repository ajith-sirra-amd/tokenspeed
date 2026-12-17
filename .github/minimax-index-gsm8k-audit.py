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

"""Recount full GSM8K answers; incomplete or errored evaluations never pass."""

import argparse
import json
import math
from pathlib import Path

QUESTIONS = 1319
THRESHOLD = 0.95


def prediction_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part["type"] == "text")
    raise ValueError("Unsupported prediction content")


def audit(reviews, predictions, report):
    expected = set(range(QUESTIONS))
    for rows in (reviews, predictions):
        if len(rows) != QUESTIONS or {r["index"] for r in rows} != expected:
            raise ValueError("Expected all 1319 unique GSM8K questions")
    scores = []
    for row in reviews:
        score = row["sample_score"]["score"]
        value = score["value"]["accuracy"]
        if score["status"] != "success" or value not in (0, 1):
            raise ValueError("Invalid per-question score")
        if not score["prediction"].strip():
            raise ValueError("Empty scored prediction")
        scores.append(value)
    for row in predictions:
        output = row["model_output"]
        if output["error"] or not output["choices"]:
            raise ValueError("Failed model prediction")
        if not prediction_text(output["choices"][0]["message"]["content"]).strip():
            raise ValueError("Empty model prediction")
    correct = int(sum(scores))
    fraction = correct / QUESTIONS
    metrics = [m for m in report["metrics"] if m["identity"]["name"] == "accuracy"]
    if len(metrics) != 1 or report["num"] != QUESTIONS:
        raise ValueError("Incomplete aggregate report")
    metric = metrics[0]
    if metric["num"] != QUESTIONS or not math.isclose(
        metric["score"], fraction, rel_tol=0, abs_tol=0.000051
    ):
        raise ValueError("Aggregate score does not match saved answers")
    return {
        "questions": QUESTIONS,
        "correct": correct,
        "accuracy": fraction,
        "threshold": THRESHOLD,
        "passed": fraction >= THRESHOLD,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    paths = {}
    for kind, pattern in (
        ("reviews", "*/reviews/*/gsm8k_main.jsonl"),
        ("predictions", "*/predictions/*/gsm8k_main.jsonl"),
        ("report", "*/reports/*/gsm8k.json"),
    ):
        matches = list(args.root.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind} file, found {len(matches)}")
        paths[kind] = matches[0]
    rows = {
        key: [json.loads(line) for line in paths[key].read_text().splitlines()]
        for key in ("reviews", "predictions")
    }
    result = audit(**rows, report=json.loads(paths["report"].read_text()))
    (args.root.parent / "accuracy-summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result), flush=True)
    if not result["passed"]:
        raise SystemExit("Full GSM8K accuracy is below 95%")


if __name__ == "__main__":
    main()
