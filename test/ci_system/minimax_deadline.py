"""Arm a host-local deadline for the user's ts-minimax containers only."""

import argparse
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def deadline_value(value):
    stamp = dt.datetime.fromisoformat(value)
    if stamp.utcoffset() != dt.timedelta(0):
        raise ValueError("Deadline must explicitly use UTC")
    return stamp


def owned_containers(raw):
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    selected = [row for row in records if row["Names"].startswith("ts-minimax")]
    if any(not re.fullmatch(r"[0-9a-f]{12,64}", row["ID"]) for row in selected):
        raise ValueError("Unexpected Docker container ID")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--enforce", action="store_true")
    args = parser.parse_args()
    if os.environ.get("RUNNER_NAME") != "tokenspeed-mi355x-01":
        raise ValueError("Only tokenspeed-mi355x-01 may arm this timer")
    deadline = deadline_value(args.deadline)
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "status.json"

    def save(value):
        value.update(
            stop_at=deadline.isoformat(),
            checked_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        temporary = status.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(status)
        print(json.dumps(value), flush=True)

    if not args.enforce:
        remaining = (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
        if not 0 < remaining <= 7200:
            raise ValueError("Arm a future deadline no more than two hours away")
        script = args.output / "enforce.py"
        script.write_text(Path(__file__).read_text())
        environment = dict(os.environ)
        environment.pop("RUNNER_TRACKING_ID", None)
        with (args.output / "enforcer.log").open("a") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(script),
                    "--enforce",
                    "--deadline",
                    args.deadline,
                    "--output",
                    str(args.output),
                ],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        for _ in range(20):
            if child.poll() is not None:
                raise RuntimeError("Host deadline process exited; inspect enforcer.log")
            if status.exists():
                report = json.loads(status.read_text())
                if report.get("pid") == child.pid and report["status"] == "armed":
                    print(json.dumps(report), flush=True)
                    return
            time.sleep(0.25)
        raise RuntimeError("Host deadline process did not acknowledge startup")

    with (args.output / "lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        last_heartbeat = 0
        while dt.datetime.now(dt.timezone.utc) < deadline:
            if time.monotonic() - last_heartbeat >= 30:
                save({"status": "armed", "pid": os.getpid()})
                last_heartbeat = time.monotonic()
            time.sleep(
                min(
                    2,
                    max(
                        0, (deadline - dt.datetime.now(dt.timezone.utc)).total_seconds()
                    ),
                )
            )
        end = time.monotonic() + 600
        removed = []
        while time.monotonic() < end:
            try:
                listing = subprocess.check_output(
                    ["docker", "ps", "--no-trunc", "--format", "{{json .}}"],
                    text=True,
                    timeout=15,
                )
                for row in owned_containers(listing):
                    subprocess.run(
                        ["docker", "rm", "--force", row["ID"]], check=True, timeout=20
                    )
                    removed.append({"id": row["ID"], "name": row["Names"]})
                usage = subprocess.run(
                    ["rocm-smi", "--showmeminfo", "vram", "--showuse", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                (args.output / "gpu-after.json").write_text(
                    json.dumps(
                        {
                            "returncode": usage.returncode,
                            "stdout": usage.stdout,
                            "stderr": usage.stderr,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                verification = subprocess.check_output(
                    ["docker", "ps", "--no-trunc", "--format", "{{json .}}"],
                    text=True,
                    timeout=15,
                )
                remaining = owned_containers(verification)
                save(
                    {
                        "status": (
                            "cleanup_verified" if not remaining else "cleanup_pending"
                        ),
                        "removed": removed,
                        "remaining": remaining,
                        "pid": os.getpid(),
                    }
                )
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                save(
                    {
                        "status": "cleanup_failed",
                        "error": str(exc),
                        "removed": removed,
                        "pid": os.getpid(),
                    }
                )
            time.sleep(10)


if __name__ == "__main__":
    main()
