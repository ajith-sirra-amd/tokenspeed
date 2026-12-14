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


# Fork qualification wrapper for the shared pipeline YAMLs.
set -euo pipefail
phase=${1:?Pass accuracy}
stage=${2:?Pass setup or tests}
[[ "$phase" == accuracy && ( "$stage" == setup || "$stage" == tests ) ]]
case "$MINIMAX_HARDWARE:$RUNNER_NAME" in
    MI350X:tokenspeed-mi350x-02|MI355X:tokenspeed-mi355x-01) ;;
    *) echo "Unexpected hardware/runner: $MINIMAX_HARDWARE:$RUNNER_NAME" >&2; exit 1 ;;
esac
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
cp test/ci_system/minimax_amd_pr_heads.json "$result_dir/public-pr-heads.json"
# Reuse the validated runtime and override only the reviewed kernel sources.
# All other tracked runtime/dependency files must retain the baseline fingerprint.
runtime_source=00d77ae59373d8e0c9ea204bd52f011433ccd2a7
image=sha256:e4a5138a072933365c5a2972212d01132fd1b1b001930cea86f08278af3a23fc
expected_source_fingerprint=25dd2b100015705f5a305c097576d97fc15080f76910f109c2cdd1296b2fee91
actual_source_fingerprint=$(git ls-files -s -- . ':!tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp8.py' ':!tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/_gluon/mxfp8.py' ':!tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py' ':!test/ci_system/minimax_amd_prepare.sh' ':!test/ci_system/minimax_runner_storage.py' ':!test/ci_system/test_minimax_runner_storage.py' ':!test/ci_system/minimax_verify_kernel_overlay.py' ':!test/ci_system/test_minimax_kernel_overlay.py' | sha256sum | cut -d ' ' -f 1)
[[ "$actual_source_fingerprint" == "$expected_source_fingerprint" ]]
python3 test/ci_system/minimax_verify_kernel_overlay.py manifest --root "$GITHUB_WORKSPACE" --output "$result_dir/kernel-overlay.json"
container="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
printf '%s\n' "$runtime_source" > "$result_dir/runtime-source-sha.txt"
printf '%s\n' "$GITHUB_SHA" > "$result_dir/harness-source-sha.txt"
if [[ "$stage" == setup ]]; then
    python3 test/ci_system/minimax_runner_storage.py --output "$result_dir/runner-storage.json"
    docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image-id.txt"
    exit 0
fi
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 test/ci_system/minimax_amd_host_admission.py \
    --output "$result_dir/host-gpu-admission.json" --wait-seconds 900
# Host networking uses the shared YAML port; refuse an occupied listener.
python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 8000)); s.close()'
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
# Mount at the image source paths too: kernel conftest prepends its sibling
# python directory ahead of PYTHONPATH. Both pytest and serving must see the
# same candidate sources, even after that path adjustment.
docker run --rm --network host --name "$container" --device /dev/kfd --device /dev/dri \
    --shm-size 16g \
    --mount "type=bind,src=$GITHUB_WORKSPACE/tokenspeed-kernel/python,dst=/workspace/tokenspeed-kernel/python,readonly" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/tokenspeed-kernel-amd/python,dst=/workspace/tokenspeed-kernel-amd/python,readonly" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/tokenspeed-kernel/test,dst=/workspace/tokenspeed-kernel/test,readonly" \
    -e PYTHONPATH=/workspace/tokenspeed-kernel/python:/workspace/tokenspeed-kernel-amd/python \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/test/ci,dst=/workspace/test/ci,readonly" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/test/ci_system,dst=/workspace/test/ci_system,readonly" \
    --mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE,readonly" \
    -e HF_HUB_CACHE -e MINIMAX_MODEL_PATH -e MINIMAX_TP -e PYTHONUNBUFFERED=1 \
    --entrypoint bash "$image" -euo pipefail -c '
    # The checkpoint mount is read-only; tokenizer and dataset downloads need
    # a writable cache. Model weights still load from MINIMAX_MODEL_PATH.
    export HF_HOME=/tmp/minimax-hf-cache
    export HF_HUB_CACHE=$HF_HOME/hub
    cleanup_results() {
        cp -a .ci-artifacts /results/ci-artifacts 2>/dev/null || true
        cp -a outputs /results/evalscope-outputs 2>/dev/null || true
        python3 -m pip freeze > /results/packages.txt
    }
    trap cleanup_results EXIT
    python3 test/ci_system/minimax_verify_kernel_overlay.py verify --manifest /results/kernel-overlay.json --output /results/kernel-overlay-loaded.json
    python3 -m pytest -q test/ci_system/test_verify_rocm_stack.py \
        --junitxml=/results/rocm-setup-tests.xml
    eval_config=test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml
    if [[ -n "${MINIMAX_MODEL_PATH:-}" ]]; then
        python3 -m test.ci_system.minimax_amd_local_eval_config \
            --config "$eval_config" --model "$MINIMAX_MODEL_PATH" \
            --output /workspace/minimax-local-eval.yaml
        cp /workspace/minimax-local-eval.* /results/
        eval_config=minimax-local-eval.yaml
    fi
    if [[ "$MINIMAX_TP" == 4 ]]; then
        python3 test/ci_system/pipeline.py execute \
            --config test/ci/ut/ut-runtime-minimax-m3.1-amd.yaml \
            --runner amd-mi35x-1gpu-test --skip-stage install \
            --result-json /results/ut-pipeline-result.json
    fi
    # Complete accuracy before the performance gate; both retain their thresholds.
    python3 test/ci_system/pipeline.py execute \
        --config "$eval_config" \
        --runner "amd-mi35x-${MINIMAX_TP}gpu-test" \
        --skip-stage install --skip-stage eval.install \
        --result-json /results/eval-pipeline-result.json
    cp -a .ci-artifacts /results/eval-ci-artifacts
    if [[ "$MINIMAX_TP" == 4 ]]; then
        perf_config=test/ci/perf/minimax-m3.1-mxfp8-nvfp4-tp4-evalscope-random-amd.yaml
        python3 -m test.ci_system.minimax_amd_local_eval_config \
            --config "$perf_config" --model "$MINIMAX_MODEL_PATH" \
            --output /workspace/minimax-local-perf.yaml
        cp /workspace/minimax-local-perf.* /results/
        python3 test/ci_system/pipeline.py execute \
            --config minimax-local-perf.yaml --runner amd-mi35x-4gpu-test \
            --skip-stage install --skip-stage perf.install \
            --result-json /results/perf-pipeline-result.json
        cp -a .ci-artifacts /results/perf-ci-artifacts
    fi

' 2>&1 | tee "$result_dir/pipeline.log"
