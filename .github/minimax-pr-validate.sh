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
[[ "$RUNNER_NAME" == tokenspeed-mi350x-02 ]]
[[ "$PR_SOURCE" =~ ^[0-9a-f]{40}$ ]]
[[ "$INDEX_DTYPE" == nvfp4 || "$INDEX_DTYPE" == mxfp4 || ( "$VALIDATION_PHASE" == ab && "$INDEX_DTYPE" == bfloat16 ) ]]
validation_case=${VALIDATION_CASE:-$INDEX_DTYPE}
[[ "$validation_case" =~ ^[a-z0-9-]+$ ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID/$validation_case/attempt-$GITHUB_RUN_ATTEMPT"
cache_dir="$RUNNER_WORKSPACE/.minimax-index-validation"
model_cache=/home/asirra/TS_Runner/_work/.minimax-model-cache
mkdir -p "$result_dir/source" "$cache_dir/triton-cache" "$cache_dir/eval-client"
git rev-parse HEAD > "$result_dir/harness-sha.txt"
git fetch --depth 1 https://github.com/ajith-sirra-amd/tokenspeed.git "$PR_SOURCE"
git archive "$PR_SOURCE" | tar -x -C "$result_dir/source"
printf '%s\n' "$PR_SOURCE" > "$result_dir/source-sha.txt"
image=$(cat "$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID/setup/image.txt")
[[ "$image" == sha256:* ]]
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
container="ts-minimax-pr-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}-${validation_case}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
mounts=()
if [[ "$VALIDATION_PHASE" != kernels && "$VALIDATION_PHASE" != comm ]]; then
    [[ -d "$model_cache" ]]
    mounts+=(--mount "type=bind,src=$model_cache,dst=/models,readonly")
    # The mounted cache lacks this small asset; fetch only the pinned template.
    python3 - "$result_dir/chat_template.jinja" <<'TEMPLATE'
import hashlib
import sys
import urllib.request
from pathlib import Path
url = "https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/chat_template.jinja"
with urllib.request.urlopen(url, timeout=30) as response:
    data = response.read()
expected = "961e3f96b2c08d26555efdfeb3b384d5e81181bf0cfc04edbadc31c6e507b431"
assert hashlib.sha256(data).hexdigest() == expected, "Checkpoint chat template digest mismatch"
Path(sys.argv[1]).write_bytes(data)
print(f"Verified official checkpoint chat template: {len(data)} bytes; sha256={expected}", flush=True)
TEMPLATE
fi
if [[ "$VALIDATION_PHASE" == accuracy || "$VALIDATION_PHASE" == qualify ]]; then
    test -f "$cache_dir/eval-client/packages.txt"
    cp "$cache_dir/eval-client/packages.txt" "$result_dir/client-packages.txt"
fi
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 .github/minimax-host-admission.py --output "$result_dir/admission.json" --wait-seconds 30
visible=0
if [[ "$VALIDATION_PHASE" == serving || "$VALIDATION_PHASE" == qualify || "$VALIDATION_PHASE" == comm ]]; then visible=0,1,2,3,4,5,6,7; fi
if [[ "$VALIDATION_PHASE" == accuracy || "$VALIDATION_PHASE" == ab ]]; then visible=0,1,2,3; fi
deadline_seconds=5400
if [[ "$VALIDATION_PHASE" == comm ]]; then deadline_seconds=1150; fi
docker run --rm --name "$container" \
    --device /dev/kfd --device /dev/dri --shm-size 32g \
    --mount "type=bind,src=$result_dir/source,dst=/candidate,readonly" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.github,dst=/checks,readonly" \
    --mount "type=bind,src=$cache_dir/triton-cache,dst=/jit" \
    --mount "type=bind,src=$cache_dir/eval-client,dst=/client" \
    "${mounts[@]}" \
    -e ROCR_VISIBLE_DEVICES="$visible" -e PYTHONUNBUFFERED=1 \
    -e TRITON_CACHE_DIR=/jit -e TOKENSPEED_KERNEL_VERBOSE=1 \
    -e PR_SOURCE -e INDEX_DTYPE -e VALIDATION_PHASE \
    --entrypoint timeout "$image" --signal=TERM --kill-after=20 "$deadline_seconds" \
    bash /checks/minimax-pr-container.sh 2>&1 | tee "$result_dir/checks.log"
