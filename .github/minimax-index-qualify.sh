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

set -Eeuo pipefail
[[ "$RUNNER_NAME" == tokenspeed-mi355x-01 ]]
mode=$1
arm=$2
[[ "$mode" == serving || "$mode" == accuracy ]]
[[ "$arm" == main || "$arm" == scorer || "$arm" == prefill ]]
if [[ "$mode" == serving && "$arm" == main ]]; then exit 2; fi
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
cache_dir="$RUNNER_WORKSPACE/.minimax-index-perf"
model_cache=/share_nfs/models
mkdir -p "$result_dir/arms" "$cache_dir/eval-client" "$cache_dir/triton-cache"
[[ -d "$model_cache" ]]
image=$(cat "$RUNNER_WORKSPACE/.minimax-index-perf/image.txt")
[[ "$image" == sha256:* ]]
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
git rev-parse HEAD > "$result_dir/harness-sha.txt"
if [[ "$mode" == accuracy && "$arm" != main ]]; then
    # The baseline evaluation completed; only its old audit parser failed.
    # Recount its saved answers without spending GPU time repeating inference.
    baseline="$RUNNER_WORKSPACE/.minimax-results/50034201297/main-accuracy"
    cp -a "$baseline" "$result_dir/main-accuracy"
    printf '%s\n' 50034201297 > "$result_dir/baseline-run.txt"
    python3 .github/minimax-index-gsm8k-audit.py "$result_dir/main-accuracy/evalscope"
fi
for source in d96e6f140695e015225b51c2a1b814a5555ae000 7e08e3d5439c309950fff8d9b41b5409db9a9562 ea05c520f29d5fd534fc55307853db711f30e445 f3777579ff17c82d67ec557faa5901faa4e4e69c; do
    if ! git cat-file -e "$source^{commit}"; then
        git fetch --depth 1 origin "$source"
    fi
done
python3 .github/minimax-index-stage-arms.py "$result_dir/arms"
container="ts-minimax-index-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
# Install the CPU evaluation client before claiming GPU admission.
if [[ "$mode" == accuracy ]]; then
    docker run --rm --name "$container" \
        --mount "type=bind,src=$cache_dir/eval-client,dst=/client" \
        --entrypoint bash "$image" -ec '
            if ! /client/venv/bin/python -c "from importlib.metadata import version; assert version(\"evalscope\") == \"1.11.1\"" 2>/dev/null; then
                python3 -m venv /client/venv
                /client/venv/bin/python -m pip install "evalscope[perf]==1.11.1"
            fi
        ' 2>&1 | tee "$result_dir/client-install.log"
fi
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
visible=0,1,2,3
if [[ "$mode" == serving ]]; then visible=0,1,2,3,4,5,6,7; fi
mkdir -p "$result_dir/$arm-$mode"
python3 .github/minimax-host-admission.py --output "$result_dir/$arm-$mode/admission.json" --wait-seconds 120
docker run --rm --name "$container" \
    --device /dev/kfd --device /dev/dri --shm-size 32g \
    --mount "type=bind,src=$model_cache,dst=/models,readonly" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$result_dir/arms,dst=/arms,readonly" \
    --mount "type=bind,src=$cache_dir/eval-client,dst=/client" \
    --mount "type=bind,src=$cache_dir/triton-cache,dst=/jit" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.github,dst=/checks,readonly" \
    -e PYTHONUNBUFFERED=1 -e ROCR_VISIBLE_DEVICES="$visible" \
    -e TOKENSPEED_KERNEL_VERBOSE=1 -e TRITON_CACHE_DIR=/jit \
    --entrypoint timeout "$image" --signal=TERM --kill-after=30 2100 \
    bash /checks/minimax-index-qualify-container.sh "$mode" "$arm" \
    2>&1 | tee "$result_dir/$arm-$mode/checks.log"
