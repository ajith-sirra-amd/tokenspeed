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

"""Test quota recovery on real temporary files without runner or GPU access."""

import gzip
import importlib.util
import os
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "runner_storage", Path(__file__).with_name("minimax_runner_storage.py")
)
storage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(storage)


def test_headroom_probe_leaves_no_file(tmp_path):
    storage.check_headroom(tmp_path, 4096)
    assert list(tmp_path.iterdir()) == []


def test_only_old_worker_logs_are_archived_without_data_loss(tmp_path):
    source = tmp_path / "diag"
    source.mkdir()
    old = source / "Worker_old.log"
    old.write_bytes(b"original evidence\n")
    os.utime(old, (1, 1))
    recent = source / "Worker_recent.log"
    recent.write_bytes(b"active worker")
    listener = source / "Runner_old.log"
    listener.write_bytes(b"listener")
    os.utime(listener, (1, 1))
    (source / "Worker_link.log").symlink_to(listener)
    archived = storage.archive_old_logs(source, tmp_path / "archive", 30000)
    assert len(archived) == 1
    assert not old.exists()
    assert gzip.open(archived[0]["archive"], "rb").read() == b"original evidence\n"
    assert recent.read_bytes() == b"active worker"
    assert listener.read_bytes() == b"listener"
    assert (source / "Worker_link.log").is_symlink()


def test_corrupt_existing_archive_never_removes_source(tmp_path):
    source = tmp_path / "diag"
    source.mkdir()
    old = source / "Worker_old.log"
    old.write_bytes(b"original evidence")
    os.utime(old, (1, 1))
    archive = tmp_path / "archive"
    archive.mkdir()
    digest = storage.hashlib.sha256(old.read_bytes()).hexdigest()
    with gzip.open(archive / f"{old.name}.{digest}.gz", "wb") as stream:
        stream.write(b"different content")
    with pytest.raises(RuntimeError, match="differs from original"):
        storage.archive_old_logs(source, archive, 30000)
    assert old.read_bytes() == b"original evidence"
