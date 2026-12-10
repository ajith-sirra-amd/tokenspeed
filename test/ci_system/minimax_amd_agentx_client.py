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

"""Repair the pinned AgentX worker before GPU replay; preserve workload logic."""

import argparse
import hashlib
import importlib.util
import json
from importlib.metadata import version
from pathlib import Path

ORIGINAL_SHA256 = "01b9cdbcedc841d6112747500d65eb0a8b846d3f46a7d2f07f26bf0f563883bb"
FIXED_SHA256 = "bebf4e54c6e20f4eae710813571636cf83ae3d76f2212f06b387e57b78c1425e"
CACHE_INITIALIZATION = """        self._conversation_cache: OrderedDict[tuple[str, int], Conversation] = (
            OrderedDict()
        )
"""
SESSION_INITIALIZATION = (
    "        self.session_manager: UserSessionManager = UserSessionManager()\n"
)


def repair_worker(path: Path) -> dict:
    """Initialize the cache before credits; retain the dataset-change reset."""
    if version("agentx-harness") != "1.0.14":
        raise ValueError("This repair requires AgentX 1.0.14")
    source = path.read_bytes()
    before = hashlib.sha256(source).hexdigest()
    if before == ORIGINAL_SHA256:
        text = (
            source.decode()
            .replace(
                CACHE_INITIALIZATION, "        self._conversation_cache.clear()\n", 1
            )
            .replace(
                SESSION_INITIALIZATION,
                SESSION_INITIALIZATION + "\n" + CACHE_INITIALIZATION,
                1,
            )
        )
        source = text.encode()
        if hashlib.sha256(source).hexdigest() != FIXED_SHA256:
            raise ValueError("Unexpected AgentX repair result")
        path.write_bytes(source)
    elif before != FIXED_SHA256:
        raise ValueError(f"Unreviewed AgentX worker source: {before}")
    return {
        "client_version": "1.0.14",
        "repair": "Initialize conversation cache before dataset notification",
        "original_worker_sha256": ORIGINAL_SHA256,
        "worker_sha256": hashlib.sha256(source).hexdigest(),
        "changed": before == ORIGINAL_SHA256,
        "workload_changed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.find_spec("aiperf.workers.worker")
    if spec is None or spec.origin is None:
        raise RuntimeError("AgentX worker source is unavailable")
    result = repair_worker(Path(spec.origin))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
