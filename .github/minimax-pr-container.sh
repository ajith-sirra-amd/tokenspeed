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
python3 /checks/minimax-pr-install.py
cd /workspace
python3 -m pip freeze > /results/packages.txt
if [[ "$VALIDATION_PHASE" == qualify ]]; then
    for phase in kernels serving accuracy; do
        VALIDATION_PHASE="$phase" bash /checks/minimax-pr-container.sh
    done
    exit 0
fi
case "$VALIDATION_PHASE" in
comm)
    timeout --signal=TERM --kill-after=20 600 python3 -m pytest -v \
        test/runtime/amd/test_draft_gemma_reduce_norm.py \
        --junitxml=/results/gemma-communication.xml
    timeout --signal=TERM --kill-after=20 240 python3 -m pytest -v \
        tokenspeed-kernel/test/amd/gfx950/ops/test_iris_residual_rmsnorm.py \
        -k test_lamport_residual_rmsnorm_matches_the_unfused_path \
        --junitxml=/results/ordinary-communication.xml
    python3 - <<'VERIFY'
from pathlib import Path
import xml.etree.ElementTree as ET
for name in ('gemma-communication', 'ordinary-communication'):
    root = ET.parse(Path('/results') / f'{name}.xml')
    assert len(root.findall('.//testcase')) == 2, name
    assert not any(root.findall(f'.//{tag}') for tag in ('failure', 'error', 'skipped')), name
VERIFY
    for tp in 4 8; do
        timeout --signal=TERM --kill-after=20 120 python3 -m torch.distributed.run --standalone --nproc-per-node "$tp" /checks/minimax-comm-bench.py
    done
    ;;
kernels)
    tests=(tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_nvfp4_indexer.py)
    if [[ "$INDEX_DTYPE" == mxfp4 ]]; then
        tests+=(tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_mxfp4_indexer.py)
    fi
    timeout --signal=TERM --kill-after=20 900 python3 -m pytest -v "${tests[@]}" --junitxml=/results/kernels.xml
    timeout --signal=TERM --kill-after=20 900 python3 -m pytest -q test/runtime/models/test_minimax_m3.py -k index_cache --junitxml=/results/config.xml
    timeout --signal=TERM --kill-after=20 900 python3 -m pytest -v test/runtime/test_msa_index_cache_memory_saver.py --junitxml=/results/release-resume.xml
    python3 - <<'VERIFY'
from pathlib import Path
import xml.etree.ElementTree as ET
for name in ('kernels', 'config', 'release-resume'):
    root = ET.parse(Path('/results') / f'{name}.xml')
    assert root.findall('.//testcase') and not root.findall('.//failure') and not root.findall('.//error'), name
    assert not root.findall('.//skipped'), name
VERIFY
    ;;
serving)
    python3 /checks/minimax-index-serving.py
    ;;
ab)
    python3 /checks/minimax-index-serving.py --verify-only
    python3 /checks/minimax-index-ab.py --index-dtype "$INDEX_DTYPE" --output /results/ab
    ;;
accuracy)
    export MINIMAX_OUTPUT=/results
    export MINIMAX_MODEL=/models/models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/ce7f4df87d2e05262f5775f373dac4772f134041
    export MINIMAX_INDEX_OPTION="--msa-index-cache-dtype $INDEX_DTYPE"
    python3 /checks/minimax-index-serving.py --verify-only
    cp /checks/minimax-index-gsm8k.yaml /workspace/.github/minimax-index-gsm8k.yaml
    set +e
    python3 test/ci_system/pipeline.py execute --config .github/minimax-index-gsm8k.yaml --runner amd-mi350-4gpu --result-json /results/pipeline.json
    result=$?
    set -e
    if [[ -f .ci-artifacts/server.log ]]; then cp .ci-artifacts/server.log /results/server.log; fi
    python3 /checks/minimax-index-gsm8k-audit.py /results/evalscope
    python3 - <<'VERIFY'
import os
from pathlib import Path
expected = f"gluon_msa_{os.environ['INDEX_DTYPE']}_decode_scores_gfx950"
assert expected in Path('/results/server.log').read_text(), expected
VERIFY
    exit "$result"
    ;;
*) exit 2 ;;
esac
