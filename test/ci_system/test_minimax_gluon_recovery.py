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

"""Exercise recovery from the runner's retained files without a GPU."""

import hashlib
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gluon_recovery", Path(__file__).with_name("minimax_amd_preflight.py")
)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def test_recovery_preserves_original_report_bytes(tmp_path):
    raw = b'{"cases": []}\n'
    path = tmp_path / "gluon-tile-timings.json"
    path.write_bytes(raw)
    result = recovery.read_recovery_evidence(tmp_path)
    assert result[path.name] == {
        "present": True,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "text": raw.decode(),
    }
    assert result["source-sha.txt"] == {"present": False}
    assert path.read_bytes() == raw


def test_recovery_does_not_dump_unbounded_logs(tmp_path):
    path = tmp_path / "gluon-kernels.log"
    path.write_bytes(b"x" * (2 * 1024**2 + 1))
    result = recovery.read_recovery_evidence(tmp_path)
    assert result[path.name]["present"] is True
    assert "error" in result[path.name]
    assert "text" not in result[path.name]
