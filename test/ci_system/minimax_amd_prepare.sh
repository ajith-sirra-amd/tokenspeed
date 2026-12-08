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
[[ "$RUNNER_NAME" == tokenspeed-mi350x-02 && "$MINIMAX_HARDWARE" == MI350X ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
image="tokenspeed-minimax-ci:$GITHUB_SHA"
# An explicit prior qualification image supports environment-only diagnostics.
reuse_image=0
if [[ "${MINIMAX_IMAGE:-}" == tokenspeed-minimax-ci:* ]]; then
    image="$MINIMAX_IMAGE"
    reuse_image=1
fi
container="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
if [[ "$stage" == setup ]]; then
    if [[ "$reuse_image" == 1 ]]; then
        docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image-id.txt"
        printf '%s\n' "$image" > "$result_dir/reused-image.txt"
        exit 0
    fi
    docker build --progress plain --file docker/Dockerfile.amd --tag "$image-base" . \
        2>&1 | tee "$result_dir/docker-build.log"
    # The runner's Docker bridge cannot resolve GitHub during partial-clone fetches.
    docker build --network host --progress plain --build-arg "BASE_IMAGE=$image-base" \
        --file test/ci_system/minimax_amd_ci.Dockerfile --tag "$image" . \
        2>&1 | tee "$result_dir/dependency-build.log"
    docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image-id.txt"
    exit 0
fi
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 test/ci_system/minimax_amd_host_admission.py \
    --output "$result_dir/host-gpu-admission.json" --wait-seconds 900
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
docker run --rm --name "$container" --device /dev/kfd --device /dev/dri \
    --shm-size 16g \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/test/ci,dst=/workspace/test/ci,readonly" \
    --mount "type=bind,src=$HF_HUB_CACHE,dst=/model-cache,readonly" \
    --mount type=bind,src=/data/hf_cache/hub,dst=/data/hf_cache/hub,readonly \
    -e HF_HUB_CACHE=/model-cache -e MINIMAX_TP -e PYTHONUNBUFFERED=1 \
    --entrypoint bash "$image" -euo pipefail -c '
    cleanup_results() {
        cp -a .ci-artifacts /results/ci-artifacts 2>/dev/null || true
        cp -a outputs /results/evalscope-outputs 2>/dev/null || true
        python3 -m pip freeze > /results/packages.txt
    }
    trap cleanup_results EXIT
    # The ROCm wheel ships unversioned copies of HIP/HSA. Resolve the SONAMEs
    # used by the source-built memory saver to those same runtime objects.
    torch_lib=$(python3 -c "import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec(\"torch\").origin).parent / \"lib\")")
    runtime_dir=/tmp/tokenspeed-rocm-runtime
    mkdir -p "$runtime_dir"
    for entry in libamdhip64.so:libamdhip64.so.7 libhsa-runtime64.so:libhsa-runtime64.so.1; do
        library=${entry%%:*}
        soname=${entry#*:}
        test -f "$torch_lib/$library"
        readelf -d "$torch_lib/$library" | sed -n "/SONAME/p"
        ln -s "$torch_lib/$library" "$runtime_dir/$library"
        ln -s "$torch_lib/$library" "$runtime_dir/$soname"
    done
    export LD_LIBRARY_PATH="$runtime_dir:$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    printf "%s\n" "$LD_LIBRARY_PATH" > /results/hip-library-path.txt
    if [[ "$MINIMAX_TP" == 4 ]]; then
        python3 test/ci_system/pipeline.py execute \
            --config test/ci/ut/ut-minimax-m3.1-amd.yaml \
            --runner amd-mi35x-1gpu-test --skip-stage install \
            --result-json /results/ut-pipeline-result.json
    fi
    python3 test/ci_system/pipeline.py execute \
        --config test/ci/eval/minimax-m3.1-mxfp8-nvfp4-evalscope-gsm8k-amd.yaml \
        --runner "amd-mi35x-${MINIMAX_TP}gpu-test" \
        --skip-stage install --skip-stage eval.install \
        --result-json /results/eval-pipeline-result.json
' 2>&1 | tee "$result_dir/pipeline.log"
