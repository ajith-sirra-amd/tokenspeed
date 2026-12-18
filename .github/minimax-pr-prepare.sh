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
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID/setup"
cache_dir="$RUNNER_WORKSPACE/.minimax-index-validation"
mkdir -p "$result_dir/source" "$cache_dir/eval-client"
git fetch --depth 1 https://github.com/ajith-sirra-amd/tokenspeed.git "$PR_SOURCE"
git archive "$PR_SOURCE" | tar -x -C "$result_dir/source"
(cd .minimax-wheels && sha256sum -c SHA256SUMS >/dev/null)
base_image=$(cat "$RUNNER_WORKSPACE/.minimax-results/50006067721/image.txt")
container="ts-minimax-prepare-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"
cleanup() { docker rm -f "$container" >/dev/null 2>&1 || true; }
trap cleanup EXIT
trap 'exit 130' INT TERM
# No /dev/kfd or /dev/dri: this builds CPU dependencies only.
docker run --name "$container" --cpus 8 \
    --mount "type=bind,src=$result_dir/source,dst=/candidate,readonly" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.github,dst=/checks,readonly" \
    --mount "type=bind,src=$GITHUB_WORKSPACE/.minimax-wheels,dst=/wheels,readonly" \
    --mount "type=bind,src=$cache_dir/eval-client,dst=/client" \
    --mount "type=bind,src=$result_dir,dst=/results" \
    -e CARGO_BUILD_JOBS=8 -e MAX_JOBS=8 -e PIP_NO_INDEX=1 -e PIP_FIND_LINKS=/wheels/runtime \
    --entrypoint timeout "$base_image" --signal=TERM --kill-after=15 1400 bash -ec '
      python3 -m pip install --no-deps --force-reinstall /wheels/runtime/tokenspeed_triton-*.whl /wheels/runtime/tokenspeed_proton-*.whl /wheels/runtime/tokenspeed_smg-*.whl /wheels/runtime/tokenspeed_smg_grpc_proto-*.whl /wheels/runtime/tokenspeed_smg_grpc_servicer-*.whl
      cp -a /candidate/. /workspace/
      export PATH="/root/.cargo/bin:$PATH"
      command -v cargo
      cd /workspace
      python3 test/ci_system/engine_cache.py --workspace /workspace
      python3 /checks/minimax-pr-engine-record.py
      python3 -m uv venv --clear /client/venv
      python3 -m uv pip install --python /client/venv/bin/python --no-index --find-links /wheels/client "evalscope[perf]==1.11.1" pip
      /client/venv/bin/evalscope eval --help >/dev/null
      /client/venv/bin/python -m pip freeze > /client/packages.txt
      cp -a /wheels/hf-cache/. /client/hf-cache/
      python3 -m pip freeze > /results/packages.txt
      python3 -c "import tokenspeed_engine; from tokenspeed_engine._host import run_host; print(tokenspeed_engine.host_binary())"
    ' 2>&1 | tee "$result_dir/prepare.log"
# Commit the successful setup once; both PRs use this exact immutable image.
docker commit "$container" "ts-minimax-validation:${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}" > "$result_dir/image.txt"
cp .minimax-wheels/client-packages.txt "$result_dir/client-packages.txt"
printf '%s\n' "$PR_SOURCE" > "$result_dir/source-sha.txt"
