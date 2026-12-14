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

"""Reject stale image files and modified overlay sources before GPU validation."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "overlay", Path(__file__).with_name("minimax_verify_kernel_overlay.py")
)
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


def test_overlay_proves_both_source_location_and_content(tmp_path):
    source = tmp_path / "candidate.py"
    source.write_bytes(b"candidate")
    expected = hashlib.sha256(b"candidate").hexdigest()
    assert (
        overlay.validate_loaded_file(source, str(source), expected)["sha256"]
        == expected
    )
    stale = tmp_path / "image.py"
    stale.write_bytes(b"candidate")
    with pytest.raises(ValueError, match="did not use the candidate"):
        overlay.validate_loaded_file(stale, str(source), expected)
    source.write_bytes(b"modified")
    with pytest.raises(ValueError, match="differs from the candidate"):
        overlay.validate_loaded_file(source, str(source), expected)
