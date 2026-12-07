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

"""Full evaluation gates must reject partial or inconsistent saved answers."""

import hashlib
import socket
import urllib.error
import urllib.request
from copy import deepcopy
from test.ci_system.minimax_amd_accuracy import TEST_SIZE, task_asset, validate_report

import pytest


def test_task_cache_verifies_original_bytes_and_survives_missing_source(tmp_path):
    content = b"task: gsm8k\n"
    source = tmp_path / "source.yaml"
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    cache = tmp_path / "cache"
    assert task_asset(source.as_uri(), digest, cache) == content
    source.unlink()
    assert task_asset(source.as_uri(), digest, cache) == content
    (cache / digest).write_bytes(b"changed task")
    with pytest.raises(ValueError, match="cached content"):
        task_asset(source.as_uri(), digest, cache)


def test_task_checksum_failure_never_populates_cache(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_bytes(b"changed task")
    digest = hashlib.sha256(b"expected task").hexdigest()
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="Unexpected content"):
        task_asset(source.as_uri(), digest, cache)
    assert not cache.exists()
    with pytest.raises(ValueError, match="SHA256"):
        task_asset(source.as_uri(), "../untrusted", cache)


@pytest.mark.parametrize("failure", ["dns", "timeout", "http503"])
def test_task_download_recovers_from_temporary_network_failure(
    tmp_path, monkeypatch, failure
):
    source = tmp_path / "source.yaml"
    content = b"pinned task"
    source.write_bytes(content)
    original = urllib.request.urlopen
    attempts = []

    def network(url, *, timeout):
        attempts.append(url)
        if len(attempts) == 1:
            if failure == "dns":
                raise urllib.error.URLError(
                    socket.gaierror(socket.EAI_AGAIN, "temporary DNS")
                )
            if failure == "timeout":
                raise TimeoutError("temporary timeout")
            raise urllib.error.HTTPError(url, 503, "unavailable", {}, None)
        return original(url, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", network)
    assert (
        task_asset(
            source.as_uri(), hashlib.sha256(content).hexdigest(), tmp_path / "cache"
        )
        == content
    )
    assert len(attempts) == 2


@pytest.mark.parametrize(
    "failure,count", [("dns", 3), ("http404", 1), ("unknown_host", 1)]
)
def test_task_download_stops_after_bounded_or_permanent_failure(
    tmp_path, monkeypatch, failure, count
):
    attempts = []

    def network(url, *, timeout):
        attempts.append(url)
        if failure == "http404":
            raise urllib.error.HTTPError(url, 404, "missing", {}, None)
        code = socket.EAI_AGAIN if failure == "dns" else socket.EAI_NONAME
        raise urllib.error.URLError(socket.gaierror(code, failure))

    monkeypatch.setattr(urllib.request, "urlopen", network)
    with pytest.raises(urllib.error.URLError):
        task_asset("https://example.invalid/task", "a" * 64, tmp_path / "cache")
    assert len(attempts) == count
    assert not (tmp_path / "cache").exists()


def evaluation():
    correct = 1270
    report = {
        "n-samples": {"gsm8k": {"original": TEST_SIZE, "effective": TEST_SIZE}},
        "config": {"limit": None},
        "results": {
            "gsm8k": {
                f"exact_match,{f}": correct / TEST_SIZE
                for f in ("strict-match", "flexible-extract")
            }
        },
    }
    samples = [
        {"doc_id": i, "filter": f, "exact_match": int(i < correct)}
        for f in ("strict-match", "flexible-extract")
        for i in range(TEST_SIZE)
    ]
    return report, samples


def test_full_test_reports_denominator_and_both_filters():
    report, samples = evaluation()
    summary = validate_report(report, samples)
    assert summary["passed"]
    assert summary["metrics"]["exact_match,strict-match"]["correct"] == 1270
    assert summary["metrics"]["exact_match,flexible-extract"]["total"] == 1319


def test_subset_cannot_pass():
    report, samples = evaluation()
    report["n-samples"]["gsm8k"]["effective"] = 32
    with pytest.raises(ValueError, match="full"):
        validate_report(report, samples)


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "filter", "aggregate", "nan", "limited"]
)
def test_incomplete_or_inconsistent_results_fail(mutation):
    report, samples = evaluation()
    if mutation == "missing":
        samples.pop()
    elif mutation == "duplicate":
        samples[-1] = deepcopy(samples[-2])
    elif mutation == "filter":
        samples = [s for s in samples if s["filter"] == "strict-match"]
    elif mutation == "aggregate":
        report["results"]["gsm8k"]["exact_match,strict-match"] = 1.0
    elif mutation == "nan":
        report["results"]["gsm8k"]["exact_match,strict-match"] = float("nan")
    else:
        report["config"]["limit"] = 1319
    with pytest.raises(ValueError):
        validate_report(report, samples)


def test_below_threshold_is_a_complete_failure():
    report, samples = evaluation()
    for sample in samples:
        sample["exact_match"] = int(sample["doc_id"] < 1187)
    for metric in report["results"]["gsm8k"]:
        report["results"]["gsm8k"][metric] = 1187 / TEST_SIZE
    summary = validate_report(report, samples)
    assert summary["complete"] and not summary["passed"]
