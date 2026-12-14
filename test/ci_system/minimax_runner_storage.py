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

"""Check runner-log headroom; preserve old worker logs before reclaiming quota.

Fork-only setup helper. Never touches current worker logs, listener logs, model
files, containers or other user directories. Archived logs keep verified bytes.
"""

import argparse
import errno
import gzip
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def check_headroom(directory: Path, size: int) -> None:
    block = os.urandom(min(size, 1024**2))
    with tempfile.NamedTemporaryFile(
        prefix="ts-minimax-quota-", dir=directory
    ) as stream:
        remaining = size
        while remaining:
            count = min(remaining, len(block))
            stream.write(block[:count])
            remaining -= count
        stream.flush()
        os.fsync(stream.fileno())


def archive_old_logs(directory: Path, destination: Path, now: float) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    archived = []
    total = 0
    for source in sorted(directory.glob("Worker_*.log")):
        if source.is_symlink() or not source.is_file():
            continue
        before = source.stat()
        if before.st_uid != os.getuid() or now - before.st_mtime < 6 * 3600:
            continue
        if before.st_size > 128 * 1024**2 - total:
            continue
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        target = destination / f"{source.name}.{digest}.gz"
        # Never overwrite an archive; a prior interrupted attempt is verified.
        if target.exists():
            if target.is_symlink():
                raise RuntimeError("Archive destination is a symlink")
        else:
            with target.open("xb") as stream:
                with gzip.GzipFile(fileobj=stream, mode="wb") as compressed:
                    compressed.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        with gzip.open(target, "rb") as stream:
            if stream.read() != raw:
                raise RuntimeError("Archived worker log differs from original")
        after = source.stat()
        if (after.st_ino, after.st_mtime_ns, after.st_size) != (
            before.st_ino,
            before.st_mtime_ns,
            before.st_size,
        ):
            raise RuntimeError("Worker log changed while being archived")
        source.unlink()
        total += len(raw)
        archived.append(
            {
                "source": str(source),
                "archive": str(target),
                "bytes": len(raw),
                "sha256": digest,
            }
        )
    return archived


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ["RUNNER_NAME"] != "tokenspeed-mi355x-01":
        raise RuntimeError("Unexpected runner")
    directory = Path.home() / "TS_Runner" / "_diag"
    destination = Path(os.environ["RUNNER_WORKSPACE"]) / ".minimax-runner-log-archive"
    report = {
        "checked_at": time.time(),
        "headroom_bytes": 16 * 1024**2,
        "archived_logs": [],
        "passed": False,
    }
    try:
        check_headroom(directory, report["headroom_bytes"])
    except OSError as exc:
        if exc.errno not in (errno.EDQUOT, errno.ENOSPC):
            raise
        report["initial_error"] = str(exc)
        report["archived_logs"] = archive_old_logs(directory, destination, time.time())
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        check_headroom(directory, report["headroom_bytes"])
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "runner_log_headroom_bytes": report["headroom_bytes"],
                "archived_logs": len(report["archived_logs"]),
                "passed": True,
            }
        )
    )


if __name__ == "__main__":
    main()
