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
trap 'printf "Serving check failed at line %s\n" "$LINENO" >&2' ERR
[[ "$RUNNER_NAME" == tokenspeed-mi350x-02 ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
git rev-parse HEAD > "$result_dir/harness-sha.txt"
printf '%s\n' ea05c520f29d5fd534fc55307853db711f30e445 > "$result_dir/source-sha.txt"
model_cache=/home/asirra/TS_Runner/_work/.minimax-model-cache
[[ -d "$model_cache" ]]
# Reuse the exact image that passed the index/runtime/allocator checks.
image=$(cat "$RUNNER_WORKSPACE/.minimax-results/50006067721/image.txt")
[[ "$image" == sha256:* ]]
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
container="ts-minimax-index-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 .github/minimax-host-admission.py --output "$result_dir/admission.json" --wait-seconds 120
docker run --rm --name "$container" \
    --device /dev/kfd --device /dev/dri --shm-size 16g \
    --mount "type=bind,src=$model_cache,dst=/models,readonly" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.github/minimax-index-serving.py,dst=/checks.py,readonly" \
    -e PYTHONUNBUFFERED=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e TOKENSPEED_KERNEL_VERBOSE=1 \
    --entrypoint timeout "$image" --signal=TERM --kill-after=30 2700 \
    python3 /checks.py 2>&1 | tee "$result_dir/checks.log"
