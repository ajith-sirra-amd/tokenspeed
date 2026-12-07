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

"""The pinned wheel cache survives a metadata service outage without trusting corruption."""

import hashlib
from test.ci_system import minimax_amd_wheel
from urllib.error import URLError

import pytest


def unavailable_metadata(*args, **kwargs):
    raise URLError("metadata service unavailable")


def test_verified_cache_needs_no_network(tmp_path, monkeypatch):
    payload = b"test wheel bytes"
    monkeypatch.setattr(
        minimax_amd_wheel, "DIGEST", hashlib.sha256(payload).hexdigest()
    )
    monkeypatch.setattr(
        minimax_amd_wheel.urllib.request, "urlopen", unavailable_metadata
    )
    cached = tmp_path / minimax_amd_wheel.FILENAME
    cached.write_bytes(payload)
    assert minimax_amd_wheel.download(tmp_path) == cached
    assert cached.read_bytes() == payload


@pytest.mark.parametrize("cached", [None, b"corrupt wheel"])
def test_missing_or_corrupt_cache_does_not_hide_network_failure(
    tmp_path, monkeypatch, cached
):
    monkeypatch.setattr(
        minimax_amd_wheel.urllib.request, "urlopen", unavailable_metadata
    )
    if cached is not None:
        (tmp_path / minimax_amd_wheel.FILENAME).write_bytes(cached)
    with pytest.raises(URLError, match="unavailable"):
        minimax_amd_wheel.download(tmp_path)
