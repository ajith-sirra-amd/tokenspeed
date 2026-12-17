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
mode=$1
arm=$2
[[ "$mode" == serving || "$mode" == accuracy ]]
[[ "$arm" == main || "$arm" == scorer || "$arm" == prefill ]]
export MINIMAX_OUTPUT="/results/$arm-$mode"
export MINIMAX_MODEL=/models/MiniMaxAI/MiniMax-M3.1-Flash
export MINIMAX_INDEX_OPTION=''
if [[ "$arm" != main ]]; then
    export MINIMAX_INDEX_OPTION='--msa-index-cache-dtype nvfp4'
fi
python3 - "$arm" "$MINIMAX_OUTPUT" <<'SELECT'
import runpy
import sys
from pathlib import Path

helpers = runpy.run_path('/checks/minimax-index-perf.py')
helpers['select_arm'](sys.argv[1], Path(sys.argv[2]), Path('/arms'))
helpers['verify_model'](Path(sys.argv[2]))
SELECT
if [[ "$mode" == serving ]]; then
    python3 /checks/minimax-index-serving.py
    exit
fi
cp /checks/minimax-index-gsm8k.yaml /workspace/.github/minimax-index-gsm8k.yaml
set +e
python3 test/ci_system/pipeline.py execute \
    --config .github/minimax-index-gsm8k.yaml --runner amd-mi35x-4gpu-test \
    --result-json "$MINIMAX_OUTPUT/pipeline.json"
result=$?
set -e
if [[ -f .ci-artifacts/server.log ]]; then
    cp .ci-artifacts/server.log "$MINIMAX_OUTPUT/server.log"
fi
python3 /checks/minimax-index-gsm8k-audit.py "$MINIMAX_OUTPUT/evalscope"
python3 - "$arm" "$MINIMAX_OUTPUT/server.log" <<'VERIFY'
import sys
from pathlib import Path

selected = 'gluon_msa_nvfp4_decode_scores_gfx950' in Path(sys.argv[2]).read_text()
if selected != (sys.argv[1] != 'main'):
    raise RuntimeError('Unexpected Gluon scorer selection for this comparison arm')
VERIFY
exit "$result"
