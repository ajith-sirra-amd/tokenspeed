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
trap 'printf "Validation failed at line %s\n" "$LINENO" >&2' ERR
[[ "$RUNNER_NAME" == tokenspeed-mi355x-01 ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
git rev-parse HEAD > "$result_dir/harness-sha.txt"
printf '%s\n' ea05c520f29d5fd534fc55307853db711f30e445 > "$result_dir/source-sha.txt"
model_root=/share_nfs/models/MiniMaxAI
# Kernel and allocator tests construct their own data and need no checkpoint.
if [[ -d "$model_root" ]]; then
    find -L "$model_root" -maxdepth 5 -name config.json > "$result_dir/model-config-paths.txt"
else
    printf 'Checkpoint directory unavailable: %s\n' "$model_root" | tee "$result_dir/model-location.txt"
fi
docker ps --format '{{.Names}} {{.Status}}' > "$result_dir/containers-before.txt"
image="ts-minimax-index:ea05c520f29d5fd534fc55307853db711f30e445"
container="ts-minimax-index-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
# Build the reviewed installation, including the published ROCm allocator.
python3 .github/minimax-host-admission.py --output "$result_dir/admission-before-build.json" --wait-seconds 120
timeout --signal=TERM --kill-after=30 3300 docker build --network host --progress plain     -f docker/Dockerfile.amd -t "$image" . 2>&1 | tee "$result_dir/build.log"
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
mkdir -p "$RUNNER_WORKSPACE/.minimax-index-perf"
cp "$result_dir/image.txt" "$RUNNER_WORKSPACE/.minimax-index-perf/image.txt"
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 .github/minimax-host-admission.py --output "$result_dir/admission.json" --wait-seconds 120
timeout --signal=TERM --kill-after=30 1500 docker run --rm --name "$container"     --device /dev/kfd --device /dev/dri --shm-size 16g     --mount "type=bind,src=$result_dir,dst=/results"     -e PYTHONUNBUFFERED=1 -e ROCR_VISIBLE_DEVICES=0     --entrypoint bash "$image" .github/minimax-index-tests.sh 2>&1 | tee "$result_dir/checks.log"
