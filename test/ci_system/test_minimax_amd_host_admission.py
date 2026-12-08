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

"""Check host GPU admission using recorded process and memory contracts."""

import json
from test.ci_system.minimax_amd_host_admission import (
    GIB,
    MAX_IDLE_RESIDENT_BYTES,
    idle_resident_bytes,
    read_admission,
)

import pytest


def idle_inventory():
    processes = [
        {"gpu": i, "process_list": [{"process_info": "No running processes detected"}]}
        for i in range(2)
    ]
    usage = {
        f"card{i}": {
            "GPU use (%)": "0",
            "VRAM Total Used Memory (B)": str((4 + i) * GIB),
            "VRAM Total Memory (B)": str(252 * GIB),
        }
        for i in range(2)
    }
    return processes, usage


def test_idle_driver_memory_is_recorded_without_allocating():
    assert idle_resident_bytes(*idle_inventory()) == [4 * GIB, 5 * GIB]


@pytest.mark.parametrize("used", [9010671616, 10149842944, MAX_IDLE_RESIDENT_BYTES])
def test_retained_driver_memory_above_eight_gib_remains_bounded(used):
    processes, usage = idle_inventory()
    usage["card1"]["VRAM Total Used Memory (B)"] = str(used)
    assert idle_resident_bytes(processes, usage) == [4 * GIB, used]


@pytest.mark.parametrize(
    "process_list", [[{"pid": 72}], [], [{"process_info": "unknown"}]]
)
def test_busy_or_unknown_process_inventory_is_rejected(process_list):
    processes, usage = idle_inventory()
    processes[0]["process_list"] = process_list
    with pytest.raises(ValueError, match="processes|telemetry"):
        idle_resident_bytes(processes, usage)


@pytest.mark.parametrize("activity", ["1", "25", "nan", "-1"])
def test_active_or_invalid_gpu_is_rejected(activity):
    processes, usage = idle_inventory()
    usage["card1"]["GPU use (%)"] = activity
    with pytest.raises(ValueError, match="active"):
        idle_resident_bytes(processes, usage)


@pytest.mark.parametrize("used", [-1, MAX_IDLE_RESIDENT_BYTES + 1, 250 * GIB])
def test_unexplained_memory_is_not_admitted(used):
    processes, usage = idle_inventory()
    usage["card1"]["VRAM Total Used Memory (B)"] = str(used)
    with pytest.raises(ValueError, match="memory"):
        idle_resident_bytes(processes, usage)


def test_repeated_identity_is_rejected():
    processes, usage = idle_inventory()
    processes[1]["gpu"] = 0
    with pytest.raises(ValueError, match="identity"):
        idle_resident_bytes(processes, usage)


def test_inconsistent_visibility_is_rejected():
    processes, usage = idle_inventory()
    usage["card2"] = usage["card1"]
    with pytest.raises(ValueError, match="disagree"):
        idle_resident_bytes(processes, usage)


@pytest.mark.parametrize("age", [-1, 121, float("inf"), float("nan")])
def test_stale_or_invalid_timestamp_is_rejected(tmp_path, age):
    processes, usage = idle_inventory()
    path = tmp_path / "admission.json"
    path.write_text(
        json.dumps(
            dict(
                processes=processes,
                usage=usage,
                checked_at=1000 - age,
                source_sha="abc",
                passed=True,
            )
        )
    )
    with pytest.raises(ValueError, match="Stale"):
        read_admission(path, source_sha="abc", now=1000)


@pytest.mark.parametrize("source_sha,passed", [("wrong", True), ("abc", False)])
def test_mismatched_or_failed_report_is_rejected(tmp_path, source_sha, passed):
    processes, usage = idle_inventory()
    path = tmp_path / "admission.json"
    path.write_text(
        json.dumps(
            dict(
                processes=processes,
                usage=usage,
                checked_at=990,
                source_sha=source_sha,
                passed=passed,
            )
        )
    )
    with pytest.raises(ValueError, match="mismatched"):
        read_admission(path, source_sha="abc", now=1000)


def test_fresh_report_preserves_device_count_and_max_reservation(tmp_path):
    processes, usage = idle_inventory()
    path = tmp_path / "admission.json"
    path.write_text(
        json.dumps(
            dict(
                processes=processes,
                usage=usage,
                checked_at=990,
                source_sha="abc",
                passed=True,
            )
        )
    )
    assert read_admission(path, source_sha="abc", now=1000) == {
        "device_count": 2,
        "resident_bytes": 5 * GIB,
    }
