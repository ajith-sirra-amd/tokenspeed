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

"""Mounted model adaptation preserves the shared CI evaluation contract."""

import shlex
from pathlib import Path
from test.ci_system.minimax_amd_local_eval_config import local_config

import pytest
import yaml

CONFIG = (
    Path(__file__).parents[1]
    / "ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml"
)


@pytest.mark.parametrize(
    "config_path",
    [
        CONFIG,
        CONFIG.parents[1]
        / "perf/minimax-m3.1-mxfp8-nvfp4-tp4-evalscope-random-amd.yaml",
    ],
)
def test_mounted_checkpoint_preserves_execution_and_evaluation(config_path):
    original = yaml.safe_load(config_path.read_text())
    changed = local_config(original, Path("/model mount/MiniMax"))
    before = shlex.split(original["server"]["command"])
    expected = before.copy()
    expected[expected.index("--model") + 1] = "/model mount/MiniMax"
    index = expected.index("--revision")
    del expected[index : index + 2]
    expected += ["--served-model-name", "MiniMaxAI/MiniMax-M3.1-Flash"]
    assert shlex.split(changed["server"]["command"]) == expected
    assert original == yaml.safe_load(config_path.read_text())
    changed["server"]["command"] = original["server"]["command"]
    assert changed == original


@pytest.mark.parametrize("flag", ["--model", "--revision"])
def test_rejects_different_checkpoint(flag):
    config = yaml.safe_load(CONFIG.read_text())
    command = shlex.split(config["server"]["command"])
    command[command.index(flag) + 1] = "different"
    config["server"]["command"] = shlex.join(command)
    with pytest.raises(ValueError, match="different model or revision"):
        local_config(config, Path("/model"))
