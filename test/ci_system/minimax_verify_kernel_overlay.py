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

"""Prove that full-model validation imports the reviewed kernel overlay."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

MODULES = {
    "tokenspeed_kernel.ops.moe._gluon.mxfp8": (
        "tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_gluon/mxfp8.py",
        "/workspace/tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_gluon/mxfp8.py",
    ),
    "tokenspeed_kernel_amd.ops.gfx950.moe.mxfp8": (
        "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp8.py",
        "/workspace/tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp8.py",
    ),
}


def validate_loaded_file(path: Path, expected_path: str, digest: str) -> dict:
    if path.resolve() != Path(expected_path).resolve():
        raise ValueError("Kernel import did not use the candidate overlay")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError("Loaded kernel source differs from the candidate manifest")
    return {"path": str(path), "sha256": actual}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["manifest", "verify"])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "manifest":
        if args.root is None:
            parser.error("manifest requires --root")
        result = {
            module: hashlib.sha256((args.root / paths[0]).read_bytes()).hexdigest()
            for module, paths in MODULES.items()
        }
    else:
        if args.manifest is None:
            parser.error("verify requires --manifest")
        expected = json.loads(args.manifest.read_text())
        result = {
            module: validate_loaded_file(
                Path(importlib.import_module(module).__file__),
                paths[1],
                expected[module],
            )
            for module, paths in MODULES.items()
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
