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

"""Recovery must preserve evidence and reject mismatched run provenance."""

import hashlib
import json
from test.ci_system.minimax_amd_recover import recover_run

import pytest

SHA = "a" * 40


@pytest.fixture
def retained(tmp_path):
    source = tmp_path / "runs" / "123"
    source.mkdir(parents=True)
    (source / "host-gpu-admission.json").write_text(
        json.dumps({"passed": True, "source_sha": SHA})
    )
    (source / "answers").mkdir()
    (source / "answers" / "samples.jsonl").write_bytes(b'{"answer":"a\xe2\x80\xa8b"}\n')
    (source / "failure.log").write_text("retained failure\n")
    return source, tmp_path / "output"


def test_recovers_all_bytes_without_claiming_source_success(retained):
    source, output = retained
    report = recover_run(source.parent, output, 123, SHA)
    assert report["recovery_complete"]
    assert "passed" not in report
    assert len(report["files"]) == 3
    for name, digest in report["files"].items():
        original = (source / name).read_bytes()
        assert (output / "recovered-123" / name).read_bytes() == original
        assert digest == hashlib.sha256(original).hexdigest()
    assert json.loads((output / "recovered-123-manifest.json").read_text()) == report


@pytest.mark.parametrize("passed,sha", [(False, SHA), (True, "b" * 40)])
def test_rejects_wrong_admission_or_revision(retained, passed, sha):
    source, output = retained
    (source / "host-gpu-admission.json").write_text(
        json.dumps({"passed": passed, "source_sha": sha})
    )
    with pytest.raises(ValueError, match="mismatch"):
        recover_run(source.parent, output, 123, SHA)
    assert not output.exists()


def test_refuses_to_overwrite_prior_recovery(retained):
    source, output = retained
    recover_run(source.parent, output, 123, SHA)
    with pytest.raises(FileExistsError):
        recover_run(source.parent, output, 123, SHA)


def test_rejects_symlinks_and_recursive_destination(retained):
    source, output = retained
    link = source / "linked"
    link.symlink_to(source / "failure.log")
    with pytest.raises(ValueError, match="symlinks"):
        recover_run(source.parent, output, 123, SHA)
    link.unlink()
    with pytest.raises(ValueError, match="inside the source"):
        recover_run(source.parent, source, 123, SHA)
