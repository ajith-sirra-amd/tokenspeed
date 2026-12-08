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

"""Recover retained run artifacts after an upload failure, without GPU work."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def recover_run(results_root: Path, output: Path, run_id: int, source_sha: str) -> dict:
    """Copy one admitted run and record SHA256 for every recovered file.

    Recovery verifies provenance and copied bytes. It does not qualify the
    source run's accuracy or performance; consumers must validate those reports.
    """
    if (
        run_id <= 0
        or len(source_sha) != 40
        or any(c not in "0123456789abcdef" for c in source_sha)
    ):
        raise ValueError("Expected a positive run ID and full source SHA")
    source = results_root / str(run_id)
    admission = json.loads((source / "host-gpu-admission.json").read_text())
    if not admission["passed"] or admission["source_sha"] != source_sha:
        raise ValueError("Source admission or SHA mismatch")
    paths = sorted(source.rglob("*"))
    if any(p.is_symlink() for p in paths):
        raise ValueError("Recovery requires regular files, not symlinks")
    destination = output / f"recovered-{run_id}"
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Recovery destination cannot be inside the source")
    shutil.copytree(source, destination)
    manifest = {}
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashlib.sha256((destination / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recovered bytes differ: {relative}")
        manifest[str(relative)] = digest
    report = {
        "source_run": run_id,
        "source_sha": source_sha,
        "recovery_complete": True,
        "files": manifest,
    }
    (output / f"recovered-{run_id}-manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-run", type=int, required=True)
    parser.add_argument("--source-sha", required=True)
    args = parser.parse_args()
    report = recover_run(
        args.results_root, args.output, args.source_run, args.source_sha
    )
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
