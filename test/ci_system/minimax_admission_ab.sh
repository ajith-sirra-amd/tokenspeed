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

# Fork-only comparison; public PRs contain no experiment harness.
set -euo pipefail
stage=${1:?Pass setup or tests}
[[ "$RUNNER_NAME" == tokenspeed-mi350x-02 && "$MINIMAX_TP" == 4 ]]
before_image=tokenspeed-minimax-ci:3cec1b1c2fe9fde18868e040c1c8e0cfc631af0c
after_image=tokenspeed-minimax-ci:08c0b94c69c6d3cca234937fc12d925f8736af45
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
if [[ "$stage" == setup ]]; then
    docker image inspect "$before_image" "$after_image" --format '{{.Id}} {{json .RepoTags}}' > "$result_dir/images.txt"
    exit 0
fi
[[ "$stage" == tests ]]
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 test/ci_system/minimax_amd_host_admission.py --output "$result_dir/host-gpu-admission.json" --wait-seconds 900
container="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
for arm in before after; do
    image="$before_image"
    [[ "$arm" != after ]] || image="$after_image"
    mkdir -p "$result_dir/$arm"
    python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 8000)); s.close()'
    echo "Fixed-length $arm: $image"
    docker run --rm --network host --name "$container" --device /dev/kfd --device /dev/dri --shm-size 16g \
        --mount "type=bind,src=$result_dir/$arm,dst=/results" \
        --mount "type=bind,src=$GITHUB_WORKSPACE/test/ci,dst=/workspace/test/ci,readonly" \
        --mount "type=bind,src=$GITHUB_WORKSPACE/test/ci_system,dst=/workspace/test/ci_system,readonly" \
        --mount "type=bind,src=$HF_HUB_CACHE,dst=/model-cache,readonly" \
        --mount type=bind,src=/data/hf_cache/hub,dst=/data/hf_cache/hub,readonly \
        -e HF_HUB_CACHE=/model-cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e MINIMAX_TP -e PYTHONUNBUFFERED=1 \
        --entrypoint bash "$image" -euo pipefail -c '
        cleanup_results() { cp -a .ci-artifacts /results/ci-artifacts 2>/dev/null || true; }
        trap cleanup_results EXIT
        python3 test/ci_system/minimax_admission_perf_client.py config .ci-artifacts/minimax-fixed.yaml
        python3 test/ci_system/pipeline.py execute --config .ci-artifacts/minimax-fixed.yaml \
            --runner amd-mi35x-4gpu-test --skip-stage install --result-json /results/perf-pipeline-result.json
    ' 2>&1 | tee "$result_dir/$arm/pipeline.log"
done
