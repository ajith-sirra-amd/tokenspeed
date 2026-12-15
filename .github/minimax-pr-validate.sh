#!/bin/bash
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

set -euo pipefail
[[ "$RUNNER_NAME" == tokenspeed-mi355x-01 ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
cp .github/minimax-pr-heads.json "$result_dir/heads.json"
git rev-parse HEAD > "$result_dir/source.txt"
image="ts-minimax-pr:${GITHUB_SHA}"
container="ts-minimax-pr-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
# Exercise the reviewed Docker installation, including the HIP source build.
docker build --network host --progress plain -f docker/Dockerfile.amd -t "$image" . 2>&1 | tee "$result_dir/build.log"
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 .github/minimax-host-admission.py --output "$result_dir/admission.json" --wait-seconds 120
docker run --rm --name "$container" --device /dev/kfd --device /dev/dri --shm-size 16g \
    --mount "type=bind,src=$result_dir,dst=/results" \
    -e PYTHONUNBUFFERED=1 -e ROCR_VISIBLE_DEVICES=0 \
    --entrypoint bash "$image" -euo pipefail -c '
    python3 -m pip install pytest pytest-asyncio pytest-timeout pyyaml
    python3 -m pip freeze > /results/packages.txt
    python3 -c "import torch; assert torch.version.hip; assert torch.cuda.is_available(); print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
    python3 -m pytest -q test/ci_system/test_rocm_setup.py test/ci_system/test_ci_path_filter.py \
        --junitxml=/results/setup.xml
    python3 -m pytest -q test/runtime/models/test_minimax_m3.py \
        test/runtime/test_minimax_m3_fused_qkv_indexer.py \
        test/runtime/test_torch_memory_saver_adapter.py \
        --junitxml=/results/runtime.xml
    python3 -m pytest -q tokenspeed-kernel/test/ops/test_nvfp4_to_mxfp8.py \
        tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py \
        --junitxml=/results/kernels.xml
    python3 - <<'"'"'PY'"'"'
from pathlib import Path
import xml.etree.ElementTree as ET
for path in Path("/results").glob("*.xml"):
    root = ET.parse(path).getroot()
    cases = root.findall(".//testcase")
    assert cases, path
    assert not root.findall(".//failure") and not root.findall(".//error"), path
    release = [c for c in cases if "release_resume" in c.attrib["name"]]
    if path.name == "kernels.xml":
        assert len(release) >= 3, len(release)
        assert not any(c.find("skipped") is not None for c in release)
    print(path.name, len(cases), "tests; release/resume", len(release), flush=True)
PY
' 2>&1 | tee "$result_dir/checks.log"
