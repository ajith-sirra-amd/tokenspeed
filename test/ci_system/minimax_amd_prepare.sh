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


# Downloads use a CPU-only container while independent GPU tests run.
set -euo pipefail
phase=${1:?Pass prepare or kernels}
[[ "$phase" == prepare || "$phase" == kernels ]]
result_dir="$RUNNER_TEMP/minimax-$GITHUB_RUN_ID"
mkdir -p "$result_dir"
image=lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950
image_id=$(docker image inspect "$image" --format '{{.Id}}')
docker image inspect "$image_id" --format '{{json .RepoDigests}}' > "$result_dir/image-digests.json"
printf '%s\n' "$image_id" > "$result_dir/image-id.txt"
download_name="ts-minimax-download-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
kernel_name="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cleanup() {
    docker rm -f "$download_name" "$kernel_name" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
common=(--rm --user "$(id -u):$(id -g)"
    --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/workspace,readonly"
    --mount "type=bind,src=$result_dir,dst=/results"
    --workdir /workspace
    -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple
    -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache
    -e XDG_CACHE_HOME=/tmp/xdg-cache -e TRITON_CACHE_DIR=/tmp/triton-cache)
docker run "${common[@]}" "$image_id" python3     test/ci_system/minimax_amd_checkpoint.py inspect --output /results/environment.json

if [[ "$phase" == prepare ]]; then
    docker run "${common[@]}" --name "$download_name"         --mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE"         -e HF_HUB_CACHE -e HF_HOME=/tmp/hf-metadata "$image_id" bash -ec '
        python3 -m venv --system-site-packages /tmp/download-env
        source /tmp/download-env/bin/activate
        python -m pip install "huggingface_hub>=1.0,<2"
        python test/ci_system/minimax_amd_checkpoint.py download             --cache-dir "$HF_HUB_CACHE" --output /results/checkpoint.json
    ' > "$result_dir/download.log" 2>&1 &
    download_pid=$!
fi

groups=()
for device in /dev/kfd /dev/dri/renderD*; do
    groups+=(--group-add "$(stat -c %g "$device")")
done
docker run "${common[@]}" "${groups[@]}" --name "$kernel_name"     --device /dev/kfd --device /dev/dri --shm-size 16g     -e PYTHONPATH=/workspace/tokenspeed-kernel/python:/workspace/tokenspeed-kernel-amd/python     "$image_id" bash -ec '
    python3 -m venv --system-site-packages /tmp/kernel-env
    source /tmp/kernel-env/bin/activate
    python -m pip install "pytest>=9" packaging psutil einops         "tokenspeed-triton>=3.9.10.post20261028"         "tokenspeed-proton>=3.9.10.post20261028"
    python -m pip freeze > /results/kernel-packages.txt
    python test/ci_system/minimax_amd_gpu_tests.py --output /results
' > "$result_dir/kernels.log" 2>&1 &
kernel_pid=$!

# Heartbeats are visible in Actions while downloads or compilation are active.
while kill -0 "$kernel_pid" 2>/dev/null ||     { [[ "$phase" == prepare ]] && kill -0 "$download_pid" 2>/dev/null; }; do
    date -u '+%Y-%m-%dT%H:%M:%SZ MiniMax preparation active'
    tail -n 8 "$result_dir/kernels.log"
    if [[ "$phase" == prepare ]]; then tail -n 3 "$result_dir/download.log"; fi
    sleep 120
done
kernel_rc=0
wait "$kernel_pid" || kernel_rc=$?
download_rc=0
if [[ "$phase" == prepare ]]; then wait "$download_pid" || download_rc=$?; fi
printf 'kernel_exit=%s download_exit=%s\n' "$kernel_rc" "$download_rc"
[[ "$kernel_rc" == 0 && "$download_rc" == 0 ]]
