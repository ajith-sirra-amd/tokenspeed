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

"""Check benchmark source isolation and arithmetic without a GPU."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "minimax_perf", Path(__file__).with_name("minimax-index-perf.py")
)
perf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(perf)


def test_source_install_removes_candidate_only_files_and_stale_bytecode(tmp_path):
    source = tmp_path / "sources"
    destination = tmp_path / "installed"
    destination.mkdir()
    (destination / "new.py").write_text("candidate")
    (destination / "old.py").write_text("candidate_old")
    (destination / "unrelated.so").write_bytes(b"compiled-library")
    bytecode = destination / "__pycache__"
    bytecode.mkdir()
    (bytecode / "old.cpython-312.pyc").write_bytes(b"stale")
    path = source / "main/python/tokenspeed/old.py"
    path.parent.mkdir(parents=True)
    path.write_text("baseline")
    files = ["python/tokenspeed/old.py", "python/tokenspeed/new.py"]
    manifest = {
        "files": files,
        "arms": {
            "main": {
                "sha": "baseline-sha",
                "hashes": {
                    files[0]: hashlib.sha256(b"baseline").hexdigest(),
                    files[1]: None,
                },
            }
        },
    }
    perf.install_arm_sources(
        "main", tmp_path, source, {"python/tokenspeed/": destination}, manifest
    )
    assert (destination / "old.py").read_text() == "baseline"
    assert not (destination / "new.py").exists()
    assert not list(bytecode.iterdir())
    assert (destination / "unrelated.so").read_bytes() == b"compiled-library"
    assert (
        json.loads((tmp_path / "source.json").read_text())["source"] == "baseline-sha"
    )


def test_source_install_rejects_unexpected_content(tmp_path):
    source = tmp_path / "main/python/tokenspeed/old.py"
    source.parent.mkdir(parents=True)
    source.write_text("tampered")
    relative = "python/tokenspeed/old.py"
    manifest = {
        "files": [relative],
        "arms": {
            "main": {
                "sha": "main",
                "hashes": {relative: hashlib.sha256(b"expected").hexdigest()},
            }
        },
    }
    with pytest.raises(ValueError, match="digest mismatch"):
        perf.install_arm_sources(
            "main",
            tmp_path,
            tmp_path,
            {"python/tokenspeed/": tmp_path / "installed"},
            manifest,
        )


def test_summary_uses_wall_time_and_counts_cache_hits():
    rows = [
        {
            "usage": {
                "prompt_tokens": 8192,
                "completion_tokens": 1024,
                "prompt_tokens_details": {"cached_tokens": 5734},
            },
            "ttft_s": 0.1,
            "tpot_s": 0.01,
        }
    ] * 4
    result = perf.summarize(rows, 10)
    assert result["output_tokens_per_second"] == 409.6
    assert result["output_tokens_per_second_per_gpu"] == 102.4
    assert result["input_tokens_per_second"] == 3276.8
    assert result["prefix_cache_hit_percent"] == pytest.approx(69.9951171875)
    assert result["mean_ttft_ms"] == 100
    assert result["mean_tpot_ms"] == 10


def test_checkpoint_verification_does_not_require_unrelated_draft_metadata(
    tmp_path, monkeypatch
):
    model = tmp_path / "model"
    draft = model / "dspark"
    draft.mkdir(parents=True)
    for directory in (model, draft):
        (directory / "config.json").write_text(
            json.dumps({"architectures": ["MiniMaxM3ForCausalLM"]})
        )
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "weights.safetensors"}})
        )
        (directory / "weights.safetensors").write_bytes(b"checkpoint-shard")
    monkeypatch.setattr(perf, "MODEL", model)
    perf.verify_model(tmp_path)
    assert len(json.loads((tmp_path / "checkpoint.json").read_text())) == 2
    (draft / "weights.safetensors").unlink()
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        perf.verify_model(tmp_path)


def test_installed_and_checkout_imports_execute_the_same_revision(tmp_path):
    relative = "python/tokenspeed/kernel.py"
    source = tmp_path / "sources"
    arm_source = source / "candidate" / relative
    arm_source.parent.mkdir(parents=True)
    code = "def score(): return 'candidate'\n"
    arm_source.write_text(code)
    manifest = {
        "files": [relative],
        "arms": {
            "candidate": {
                "sha": "candidate-sha",
                "hashes": {relative: hashlib.sha256(code.encode()).hexdigest()},
            }
        },
    }
    roots = {}
    for name in ("packages", "checkout"):
        package = tmp_path / name / "tokenspeed"
        package.mkdir(parents=True)
        (package / "kernel.py").write_text("def score(): return 'stale'\n")
        roots[name] = {"python/tokenspeed/": package}
    perf.install_arm_roots("candidate", tmp_path, source, roots, manifest)
    for name, packages in roots.items():
        spec = importlib.util.spec_from_file_location(
            name, packages["python/tokenspeed/"] / "kernel.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.score() == "candidate"
