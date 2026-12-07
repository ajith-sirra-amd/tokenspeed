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

"""Build a deterministic probe table from pinned upstream AITER kernel choices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

AITER_REVISION = "22c18880b95c44a3bfdebdf4ab2dd9e7b15eb861"


def load_module(source: Path, name: str):
    spec = importlib.util.spec_from_file_location(
        name, source / "aiter/ops" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare(source: Path, output: Path) -> dict:
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != AITER_REVISION:
        raise ValueError(f"Unexpected AITER revision: {revision}")
    changed = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )
    if changed:
        raise ValueError("The pinned AITER checkout has tracked modifications")
    common = load_module(source, "moe_nvfp4_common")
    dispatch = load_module(source, "moe_nvfp4_dispatch")
    original = source / "aiter/configs/tuned_moe_nvfp4.csv"
    with original.open() as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [
            dict(row)
            for row in reader
            if row["model_dim"] == "6144"
            and row["inter_dim"] in ("768", "384")
            and row["expert"] == "128"
            and row["topk"] == "4"
            and row["dtype"] == "torch.bfloat16"
            and row["cu_num"] == "256"
        ]
    # TP8 ships no large-batch row. Use its 1024-row tile with the upstream
    # BF16-input variant for the explicit 2048-row correctness case.
    tp8 = [r for r in rows if r["inter_dim"] == "384" and r["token"] == "1024"]
    if len(tp8) != 1 or any(
        r["inter_dim"] == "384" and int(r["token"]) > 1024 for r in rows
    ):
        raise ValueError("Unexpected pinned TP8 dispatch coverage")
    extra = dict(tp8[0], token="2048")
    extra["kernelName1"] = common.inbf16_twin(extra["kernelName1"])
    rows.append(extra)
    for row in rows:
        row["kernelName2"] = common.reduce_twin(row["kernelName2"])
        # Atomic-kernel timing/error columns do not describe the selected reduce
        # variants. Preserve geometry and choices, never publish stale timings.
        for name in ("us1", "err1", "us2", "err2", "us", "tflops", "bw"):
            row[name] = ""
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "nvfp4-deterministic.csv"
    with destination.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tables = dispatch.read_dispatch_csv(str(destination), 256)
    expected = {(6144, i, 128, 4, "bf16") for i in (384, 768)}
    if set(tables) != expected or any(
        not common.parse_kernel(s2)["reduce"]
        for table in tables.values()
        for _, _, s2 in table
    ):
        raise ValueError(
            "Probe table must cover both TP shapes with deterministic reduction"
        )
    manifest = {
        "source_sha": revision,
        "source_repository": "https://github.com/ROCm/aiter",
        "upstream_pr": "https://github.com/ROCm/aiter/pull/7606",
        "source_csv_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
        "probe_csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "rows": len(rows),
        "scope": "Deterministic native-NVFP4 correctness probe; upstream kernels, no serving or performance claim",
    }
    (output / "nvfp4-source.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output)), flush=True)
