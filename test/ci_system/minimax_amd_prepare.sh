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


# The CPU-only download survives GPU jobs, which publish results promptly.
set -euo pipefail
phase=${1:?Pass prepare, kernels, conversion, stack, or experts}
[[ "$phase" == prepare || "$phase" == kernels || "$phase" == conversion || "$phase" == stack || "$phase" == experts ]]
result_dir="$RUNNER_TEMP/minimax-$GITHUB_RUN_ID"
mkdir -p "$result_dir"
image=${MINIMAX_IMAGE:-lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950}
image_id=$(docker image inspect "$image" --format '{{.Id}}')
docker image inspect "$image_id" --format '{{json .RepoDigests}}' > "$result_dir/image-digests.json"
printf '%s\n' "$image_id" > "$result_dir/image-id.txt"
revision=ce7f4df87d2e05262f5775f373dac4772f134041
download_name="ts-minimax-download-${revision:0:12}"
download_dir="$HF_HUB_CACHE/.tokenspeed-minimax-$revision"
kernel_name="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cleanup() {
    docker rm -f "$kernel_name" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
common=(--user "$(id -u):$(id -g)"
    --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/workspace,readonly"
    --mount "type=bind,src=$result_dir,dst=/results"
    --workdir /workspace
    -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple
    -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache
    -e XDG_CACHE_HOME=/tmp/xdg-cache -e TRITON_CACHE_DIR=/tmp/triton-cache)
docker run --rm "${common[@]}" --entrypoint python3 "$image_id" \
    test/ci_system/minimax_amd_checkpoint.py inspect --output /results/environment.json

if [[ "$phase" == stack ]]; then
    while IFS= read -r candidate; do
        short_id=${candidate#sha256:}
        docker run --rm "${common[@]}" --entrypoint python3 "$candidate" \
            test/ci_system/minimax_amd_checkpoint.py inspect \
            --output "/results/stack-${short_id:0:12}.json"
    done < <(docker image ls --filter "reference=vllm/*" --format '{{.ID}}' | sort -u)
    exit 0
fi

if [[ "$phase" == prepare ]]; then
    if docker container inspect "$download_name" >/dev/null 2>&1; then
        owner=$(docker inspect "$download_name" --format '{{index .Config.Labels "tokenspeed.minimax.revision"}}')
        [[ "$owner" == "$revision" ]] || { echo 'Download container ownership mismatch'; exit 1; }
        state=$(docker inspect "$download_name" --format '{{.State.Status}} {{.State.ExitCode}}')
        if [[ "$state" == exited* && "$state" != 'exited 0' ]]; then
            docker logs "$download_name" > "$result_dir/previous-download.log" 2>&1
            docker rm "$download_name"
        fi
    fi
    if ! docker container inspect "$download_name" >/dev/null 2>&1; then
        mkdir -p "$download_dir"
        cp test/ci_system/minimax_amd_checkpoint.py "$download_dir/download.py"
        docker run --detach --name "$download_name" \
            --label "tokenspeed.minimax.revision=$revision" \
            --user "$(id -u):$(id -g)" \
            --mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE" \
            --workdir "$download_dir" -e HF_HUB_CACHE -e HF_HOME=/tmp/hf-metadata \
            -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple \
            -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache \
            --entrypoint timeout "$image_id" 10800 bash -ec '
            python3 -m venv --system-site-packages /tmp/download-env
            source /tmp/download-env/bin/activate
            python -m pip install "huggingface_hub>=1.0,<2"
            python download.py download --cache-dir "$HF_HUB_CACHE" --output checkpoint.json
        '
    fi
fi

download_status() {
    if docker container inspect "$download_name" >/dev/null 2>&1; then
        docker inspect "$download_name" --format '{{json .State}}' > "$result_dir/download-state.json"
        docker logs --tail 12 "$download_name" > "$result_dir/download-tail.log" 2>&1
        cat "$result_dir/download-state.json" "$result_dir/download-tail.log"
    fi
    if [[ -f "$download_dir/checkpoint.json" ]]; then
        cp "$download_dir/checkpoint.json" "$result_dir/checkpoint.json"
    fi
}

environment_dir="$RUNNER_WORKSPACE/.minimax-env-${image_id#sha256:}"
mkdir -p "$environment_dir"
groups=()
for device in /dev/kfd /dev/dri/renderD*; do
    groups+=(--group-add "$(stat -c %g "$device")")
done
docker run --rm "${common[@]}" "${groups[@]}" --name "$kernel_name" \
    --device /dev/kfd --device /dev/dri --shm-size 16g \
    --mount "type=bind,src=$environment_dir,dst=/runner-env" \
    -e BRINGUP_PHASE="$phase" \
    -e PYTHONPATH=/workspace/tokenspeed-kernel/python:/workspace/tokenspeed-kernel-amd/python \
    --entrypoint bash "$image_id" -ec '
    # A nested venv inherits base Python, not the image venv containing Torch.
    python3 -c "import site; print(chr(10).join(site.getsitepackages()))" > /tmp/image-sites
    if [[ ! -x /runner-env/kernel/bin/python ]]; then
        python3 -m venv --system-site-packages /runner-env/kernel
    fi
    site_dir=$(/runner-env/kernel/bin/python -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
    cp /tmp/image-sites "$site_dir/image-stack.pth"
    source /runner-env/kernel/bin/activate
    python -c "import torch; print(\"Inherited Torch:\", torch.__version__, torch.version.hip)"
    export PIP_CACHE_DIR=/runner-env/pip-cache
    python -m pip install "pytest>=9" packaging psutil einops \
        "tokenspeed-triton>=3.9.10.post20261028" \
        "tokenspeed-proton>=3.9.10.post20261028" \
        "tokenspeed-iris==0.0.0.post20261031" "torch_memory_saver==0.0.9.post1"
    python -m pip freeze > /results/kernel-packages.txt
    python test/ci_system/minimax_amd_gpu_tests.py --output /results --phase "$BRINGUP_PHASE"
' > "$result_dir/kernels.log" 2>&1 &
kernel_pid=$!

while kill -0 "$kernel_pid" 2>/dev/null; do
    date -u '+%Y-%m-%dT%H:%M:%SZ MiniMax GPU validation active'
    tail -n 8 "$result_dir/kernels.log"
    download_status
    sleep 120
done
kernel_rc=0
wait "$kernel_pid" || kernel_rc=$?
download_status
printf 'kernel_exit=%s; download readiness is recorded separately\n' "$kernel_rc"
exit "$kernel_rc"
