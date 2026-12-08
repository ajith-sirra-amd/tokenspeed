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

"""Host-side GPU admission without allocating GPU contexts."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

GIB = 1024**3
MAX_IDLE_RESIDENT_BYTES = 16 * GIB


def idle_resident_bytes(processes: list, usage: dict) -> list[int]:
    """Require every enumerated GPU to have no process and zero activity.

    Bound resident memory to 16 GiB per GPU. Idle driver reservations observed
    after completed jobs can exceed 8 GiB even with no processes or activity.
    Missing or ambiguous telemetry fails closed.
    """
    if not processes or not isinstance(processes, list) or not usage:
        raise ValueError("Missing GPU process or memory inventory")
    indices = set()
    resident = {}
    for row in processes:
        index = row["gpu"]
        if type(index) is not int or index < 0 or index in indices:
            raise ValueError("Invalid or repeated GPU identity")
        indices.add(index)
        process_list = row["process_list"]
        if process_list != [{"process_info": "No running processes detected"}]:
            raise ValueError(
                f"GPU {index} has processes or unrecognized process telemetry"
            )
        memory = usage[f"card{index}"]
        activity = float(memory["GPU use (%)"])
        used = int(memory["VRAM Total Used Memory (B)"])
        total = int(memory["VRAM Total Memory (B)"])
        if not math.isfinite(activity) or activity != 0:
            raise ValueError(f"GPU {index} is active")
        if (
            not 0 <= used <= MAX_IDLE_RESIDENT_BYTES
            or total < 128 * GIB
            or used >= total
        ):
            raise ValueError(f"GPU {index} has unexplained memory occupancy")
        resident[index] = used
    expected = set(range(len(processes)))
    if indices != expected or set(usage) != {f"card{i}" for i in expected}:
        raise ValueError("GPU process and memory inventories disagree")
    return [resident[i] for i in range(len(processes))]


def read_admission(path: Path, *, source_sha: str, now: float) -> dict:
    """Accept only a fresh, successful observation for this exact source."""
    report = json.loads(path.read_text())
    age = now - report["checked_at"]
    if (
        report["source_sha"] != source_sha
        or report["passed"] is not True
        or not math.isfinite(age)
        or not 0 <= age <= 120
    ):
        raise ValueError("Stale, failed or mismatched host GPU admission")
    resident = idle_resident_bytes(report["processes"], report["usage"])
    return {"device_count": len(resident), "resident_bytes": max(resident)}


def observe(command: list[str]):
    result = subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=20
    )
    return json.loads(result.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-seconds", type=int, required=True)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("wait-seconds must be nonnegative")
    deadline = time.monotonic() + args.wait_seconds
    while True:
        processes = observe(["amd-smi", "process", "--json"])
        usage = observe(["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"])
        report = {
            "source_sha": os.environ["GITHUB_SHA"],
            "checked_at": time.time(),
            "processes": processes,
            "usage": usage,
            "passed": False,
        }
        try:
            resident = idle_resident_bytes(processes, usage)
        except (ValueError, KeyError, TypeError) as exc:
            report["reason"] = str(exc)
        else:
            report.update(passed=True, resident_bytes=resident)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        if report["passed"]:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                "Host GPU admission did not become idle before the deadline"
            )
        time.sleep(min(120, remaining))


if __name__ == "__main__":
    main()
