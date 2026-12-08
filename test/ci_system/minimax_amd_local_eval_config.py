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

"""Adapt the shared evaluation YAML to an already mounted checkpoint."""

import argparse
import json
import shlex
from pathlib import Path
from test.ci_system.minimax_amd_checkpoint import MODEL, REVISION, verify_snapshot

import yaml


def local_config(config: dict, model: Path) -> dict:
    """Change only checkpoint location; preserve every execution/evaluation setting."""
    result = dict(config)
    result["server"] = dict(config["server"])
    command = shlex.split(config["server"]["command"])
    model_index = command.index("--model") + 1
    revision_index = command.index("--revision")
    if command[model_index] != MODEL or command[revision_index + 1] != REVISION:
        raise ValueError("The shared YAML uses a different model or revision")
    original = config["server"]["command"]
    model_arg = f"--model {MODEL}"
    revision_arg = f"--revision {REVISION}"
    if original.count(model_arg) != 1 or original.count(revision_arg) != 1:
        raise ValueError("Unsupported model or revision argument formatting")
    # Preserve shell expansion of TP_SIZE and all other YAML arguments verbatim.
    result["server"]["command"] = original.replace(
        model_arg, f"--model {shlex.quote(str(model))}", 1
    ).replace(revision_arg, "", 1)
    result["server"]["command"] += f" --served-model-name {MODEL}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = verify_snapshot(args.model, expected_revision=None)
    # A local directory cannot authenticate a Hub commit. Record that distinction.
    checkpoint["requested_hub_revision"] = REVISION
    checkpoint["revision_verified"] = False
    args.output.with_suffix(".checkpoint.json").write_text(
        json.dumps(checkpoint, indent=2) + "\n"
    )
    config = yaml.safe_load(args.config.read_text())
    args.output.write_text(yaml.safe_dump(local_config(config, args.model)))


if __name__ == "__main__":
    main()
