#!/bin/bash
set -Eeuo pipefail
[[ "$RUNNER_NAME" == tokenspeed-mi355x-01 ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir" "$RUNNER_WORKSPACE/.minimax-index-perf/triton-cache"
git rev-parse HEAD > "$result_dir/source-sha.txt"
image=$(cat "$RUNNER_WORKSPACE/.minimax-index-perf/image.txt")
[[ "$image" == sha256:* ]]
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/image.txt"
container="ts-minimax-native-fp4-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
flock -n "$minimax_gpu_lock"
python3 .github/minimax-host-admission.py --output "$result_dir/admission.json" --wait-seconds 30
docker run --rm --name "$container" \
    --device /dev/kfd --device /dev/dri --shm-size 32g \
    --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/candidate,readonly" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    --mount "type=bind,src=$RUNNER_WORKSPACE/.minimax-index-perf/triton-cache,dst=/jit" \
    -e PYTHONUNBUFFERED=1 -e ROCR_VISIBLE_DEVICES=0 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e TRITON_CACHE_DIR=/jit \
    --entrypoint timeout "$image" --signal=TERM --kill-after=20 1000 \
    bash -c 'set -euo pipefail
      python3 /candidate/.github/minimax-native-fp4-install.py
      cd /candidate
      python3 -m pytest -q tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_mxfp4_indexer.py tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_nvfp4_indexer.py --junitxml=/results/kernels.xml
      python3 -m pytest -q test/runtime/models/test_minimax_m3.py -k index_cache --junitxml=/results/config.xml
      python3 -m pytest -q test/runtime/test_msa_index_cache_memory_saver.py --junitxml=/results/release-resume.xml
    ' 2>&1 | tee "$result_dir/experiment.log"
