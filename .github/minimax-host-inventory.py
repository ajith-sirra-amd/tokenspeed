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

"""Read-only GPU process and container ownership diagnostics."""

import json
import os
import subprocess
from pathlib import Path


def read_command(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def main():
    assert os.environ["RUNNER_NAME"] == "tokenspeed-mi350x-02"
    output = (
        Path(os.environ["RUNNER_WORKSPACE"])
        / ".minimax-results"
        / os.environ["GITHUB_RUN_ID"]
    )
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "processes": read_command(["amd-smi", "process", "--json"]),
        "usage": read_command(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"]
        ),
    }
    inventory = read_command(
        [
            "docker",
            "ps",
            "--format",
            '{"ID":"{{.ID}}","Names":"{{.Names}}","Image":"{{.Image}}","Status":"{{.Status}}"}',
        ]
    )
    report["container_inventory"] = inventory
    containers = []
    if inventory["returncode"] == 0:
        for line in inventory["stdout"].splitlines():
            row = json.loads(line)
            identity = {key: row[key] for key in ("ID", "Names", "Status", "Image")}
            identity["processes"] = read_command(
                ["docker", "top", row["ID"], "-eo", "pid,user,comm"]
            )
            containers.append(identity)
    report["containers"] = containers
    pids = set()
    if report["processes"]["returncode"] == 0:
        for gpu in json.loads(report["processes"]["stdout"]):
            for row in gpu["process_list"]:
                info = row["process_info"]
                if isinstance(info, dict) and isinstance(info.get("pid"), int):
                    pids.add(info["pid"])
    if pids:
        report["owners"] = read_command(
            [
                "ps",
                "-p",
                ",".join(str(pid) for pid in sorted(pids)),
                "-o",
                "pid,user,comm",
            ]
        )
    (output / "ownership.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "containers": containers,
                "owners": report.get("owners"),
                "usage": report["usage"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
