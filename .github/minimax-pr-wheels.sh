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
mkdir -p .minimax-wheels/client .minimax-wheels/runtime
# Resolve on a CPU runner; MI350X installs the resulting wheels offline.
python -m pip wheel --wheel-dir .minimax-wheels/client --index-url https://pypi.org/simple 'evalscope[perf]==1.11.1' pip
python -m pip download --no-deps --only-binary=:all: --dest .minimax-wheels/runtime --index-url https://pypi.org/simple \
    tokenspeed-triton==3.9.10.post20261216 tokenspeed-proton==3.9.10.post20261216 \
    tokenspeed-smg==1.17.1.post20261217 tokenspeed-smg-grpc-proto==0.8.0.post20261217 \
    tokenspeed-smg-grpc-servicer==0.18.1.post20261217
python -m pip wheel --wheel-dir .minimax-wheels/runtime --index-url https://pypi.org/simple \
    'setuptools>=70' wheel 'nanobind>=2.13.0' tokenspeed-spdlog==1.15.1 'cmake>=3.22' 'ninja>=1.11' setproctitle
python -m venv .minimax-client
.minimax-client/bin/pip install --no-index --find-links .minimax-wheels/client 'evalscope[perf]==1.11.1'
.minimax-client/bin/evalscope eval --help >/dev/null
HF_HOME="$PWD/.minimax-wheels/hf-cache" .minimax-client/bin/python - <<'DATASET'
from datasets import load_dataset
for split, count in (('train', 7473), ('test', 1319)):
    data = load_dataset('openai/gsm8k', 'main', revision='740312add88f781978c0658806c59bc2815b9866', split=split)
    assert len(data) == count, (split, len(data))
DATASET
.minimax-client/bin/pip freeze > .minimax-wheels/client-packages.txt
(cd .minimax-wheels && find client runtime hf-cache -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
