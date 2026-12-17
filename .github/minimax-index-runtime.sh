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
source_sha=2e69b00ed5ef66018f2c6ed06af282c05d6a88bb
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
source_dir="$RUNNER_WORKSPACE/.minimax-index-perf/runtime-source-$GITHUB_RUN_ID"
mkdir -p "$source_dir" "$result_dir"
printf '%s\n' "$source_sha" > "$result_dir/source-sha.txt"
if ! git cat-file -e "$source_sha^{commit}"; then
    git fetch --depth 1 origin "$source_sha"
fi
git archive "$source_sha" | tar -x -C "$source_dir"
image=$(cat "$RUNNER_WORKSPACE/.minimax-index-perf/image.txt")
[[ "$image" == sha256:* ]]
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
container="ts-minimax-index-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 .github/minimax-host-admission.py --output "$result_dir/admission.json" --wait-seconds 30
docker run --rm --name "$container" \
    --device /dev/kfd --device /dev/dri --shm-size 32g \
    --mount "type=bind,src=$source_dir,dst=/candidate,readonly" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.github,dst=/checks,readonly" \
    --mount "type=bind,src=$RUNNER_WORKSPACE/.minimax-index-perf/triton-cache,dst=/jit" \
    -e PYTHONUNBUFFERED=1 -e ROCR_VISIBLE_DEVICES=0 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TRITON_CACHE_DIR=/jit \
    --entrypoint timeout "$image" --signal=TERM --kill-after=20 600 \
    bash -c 'set -euo pipefail
      python3 -m pip install pytest-timeout==2.4.0 pytest-asyncio==1.3.0
      python3 /checks/minimax-index-install.py
      cd /candidate
      python3 -m pytest -q --timeout=180 \
        test/runtime/models/test_minimax_m3.py \
        test/runtime/test_minimax_m3_fused_qkv_indexer.py \
        test/runtime/test_attention_model_contract.py \
        test/runtime/test_cache_setup.py \
        test/runtime/test_draft_advance_seqlens.py \
        test/runtime/test_server_args_attention_backends.py \
        test/runtime/test_torch_memory_saver_adapter.py \
        --junitxml=/results/runtime.xml
      python3 -m pytest -v --timeout=180 \
        test/runtime/test_deepseek_v41_dspark.py::test_checkpoint_model_config_and_no_draft_paged_attention[temporary] \
        --junitxml=/results/deepseek-config.xml
      python3 -m pytest -v --timeout=180 \
        test/runtime/test_msa_index_cache_memory_saver.py \
        --junitxml=/results/release-resume.xml
    ' 2>&1 | tee "$result_dir/runtime.log"
