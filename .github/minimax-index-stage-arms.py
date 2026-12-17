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

"""Stage the exact source delta for three benchmark arms in one environment."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ARMS = {
    "main": "d96e6f140695e015225b51c2a1b814a5555ae000",
    "cache": "7e08e3d5439c309950fff8d9b41b5409db9a9562",
    "scorer": "ea05c520f29d5fd534fc55307853db711f30e445",
    "prefill": "f3777579ff17c82d67ec557faa5901faa4e4e69c",
}
PREFIXES = (
    "python/tokenspeed/",
    "tokenspeed-kernel/python/tokenspeed_kernel/",
    "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/",
)


def main():
    output = Path(sys.argv[1])
    changed = sorted(
        set().union(
            *(
                subprocess.check_output(
                    ["git", "diff", "--name-only", ARMS["main"], sha], text=True
                ).splitlines()
                for sha in ARMS.values()
            )
        )
    )
    files = [
        path
        for path in changed
        if path.startswith(PREFIXES) and not path.endswith(".md")
    ]
    if any(not path.endswith(".py") for path in files):
        raise ValueError(
            "Non-Python runtime delta requires a separately built environment"
        )
    manifest = {"arms": {}, "files": files}
    for arm, sha in ARMS.items():
        hashes = {}
        tree = set(
            subprocess.check_output(
                ["git", "ls-tree", "-r", "--name-only", sha], text=True
            ).splitlines()
        )
        for relative in files:
            if relative not in tree:
                hashes[relative] = None
                continue
            data = subprocess.check_output(["git", "show", f"{sha}:{relative}"])
            path = output / arm / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashes[relative] = hashlib.sha256(data).hexdigest()
        manifest["arms"][arm] = {"sha": sha, "hashes": hashes}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
