#!/usr/bin/env bash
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

# Fork-only validation; this harness is not part of the public PR.
set -euo pipefail
test "$RUNNER_NAME" = tokenspeed-mi355x-01
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 test/ci_system/minimax_amd_host_admission.py --output "$result_dir/host-gpu-admission.json" --wait-seconds 0
# Reuse the exact tested toolchain and its cache, without rebuilding runtime.
image=sha256:2f465be379b49b16f37b54c1bfed4ce7d32f9cd4956fc70c7d5c3b2b1d839262
environment_dir="$RUNNER_WORKSPACE/.minimax-env-dcc099d8f37cbc3bbf504b88122592e82f86999789e8fb06204601faea6de487"
test -x "$environment_dir/kernel/bin/python"
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image-id.txt"
printf '%s\n' "$GITHUB_SHA" > "$result_dir/source-sha.txt"
container="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
groups=()
for device in /dev/kfd /dev/dri/renderD*; do
    groups+=(--group-add "$(stat -c %g "$device")")
done
docker run --rm --name "$container" --user "$(id -u):$(id -g)" "${groups[@]}" \
    --device /dev/kfd --device /dev/dri --shm-size 16g \
    --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/workspace,readonly" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$environment_dir,dst=/runner-env" \
    --workdir /workspace -e PYTHONUNBUFFERED=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e HIP_VISIBLE_DEVICES=0 \
    -e TRITON_CACHE_DIR=/runner-env/triton-cache \
    -e XDG_CACHE_HOME=/tmp/xdg-cache -e TORCH_EXTENSIONS_DIR=/runner-env/torch-extensions \
    -e PYTHONPATH=/workspace/tokenspeed-kernel/python:/workspace/tokenspeed-kernel-amd/python \
    --entrypoint bash "$image" -euo pipefail -c '
    source /runner-env/kernel/bin/activate
    python -m pip freeze > /results/packages.txt
    python -c "import torch, tokenspeed_kernel, tokenspeed_kernel_amd; print(torch.__version__, torch.version.hip, torch.cuda.get_device_properties(0)); print(tokenspeed_kernel.__file__, tokenspeed_kernel_amd.__file__)"
    python -m pytest -x -vv -s -p no:cacheprovider \
        tokenspeed-kernel/test/ops/test_nvfp4_to_mxfp8.py \
        tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py \
        --junitxml=/results/gluon-kernels.xml
    python test/ci_system/minimax_gluon_tile_probe.py --output /results/gluon-tile-timings.json
' 2>&1 | tee "$result_dir/gluon-kernels.log"
