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
phase=$1
case "$phase" in
    main|cache|scorer|main-repeat|prefill) ;;
    *) printf 'Unknown comparison phase: %s\n' "$phase" >&2; exit 2 ;;
esac
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir/arms" "$RUNNER_WORKSPACE/.minimax-index-perf/triton-cache"
git rev-parse HEAD > "$result_dir/harness-sha.txt"
image=$(cat "$RUNNER_WORKSPACE/.minimax-index-perf/image.txt")
[[ "$image" == sha256:* ]]
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
[[ -f /share_nfs/models/MiniMaxAI/MiniMax-M3.1-Flash/model.safetensors.index.json ]]
for source in d96e6f140695e015225b51c2a1b814a5555ae000 7e08e3d5439c309950fff8d9b41b5409db9a9562 ea05c520f29d5fd534fc55307853db711f30e445 f3777579ff17c82d67ec557faa5901faa4e4e69c; do
    if ! git cat-file -e "$source^{commit}"; then
        git fetch --depth 1 origin "$source"
    fi
done
python3 .github/minimax-index-stage-arms.py "$result_dir/arms"
test_mount=()
if [[ "$phase" == prefill ]]; then
    prefill_source=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["arms"]["prefill"]["sha"])' "$result_dir/arms/manifest.json")
    git show "$prefill_source:tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py" > "$result_dir/prefill-test.py"
    test_mount=(--mount "type=bind,src=$result_dir/prefill-test.py,dst=/workspace/tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py,readonly")
fi
container="ts-minimax-index-perf-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
arm="${phase%-repeat}"
mkdir -p "$result_dir/$phase"
python3 .github/minimax-host-admission.py --output "$result_dir/$phase/admission.json" --wait-seconds 120
docker run --rm --name "$container" \
    "${test_mount[@]}" \
    --device /dev/kfd --device /dev/dri --shm-size 32g \
    --mount 'type=bind,src=/share_nfs/models,dst=/models,readonly' \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$RUNNER_WORKSPACE/.minimax-index-perf/triton-cache,dst=/jit" \
    --mount "type=bind,src=$result_dir/arms,dst=/arms,readonly" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.github/minimax-index-perf.py,dst=/benchmark.py,readonly" \
    -e PYTHONUNBUFFERED=1 -e ROCR_VISIBLE_DEVICES=0,1,2,3 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TRITON_CACHE_DIR=/jit \
    --entrypoint timeout "$image" --signal=TERM --kill-after=30 2100 \
    python3 /benchmark.py --arm "$arm" --output "/results/$phase" \
    2>&1 | tee "$result_dir/$phase/client.log"
