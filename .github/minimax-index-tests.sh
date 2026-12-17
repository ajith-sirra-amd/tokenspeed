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


set -euo pipefail
python3 -m pip install pytest pytest-asyncio pytest-timeout pyyaml
python3 -m pip freeze > /results/packages.txt
python3 - <<'CHECK'
import torch
import tokenspeed, tokenspeed_kernel, tokenspeed_kernel_amd
assert torch.version.hip and torch.cuda.is_available()
print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0), flush=True)
for module in (tokenspeed, tokenspeed_kernel, tokenspeed_kernel_amd):
    print(module.__name__, module.__file__, flush=True)
assert 'gfx950' in torch.cuda.get_device_properties(0).gcnArchName
CHECK
rc=0
python3 -m pytest -v --timeout=180     tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py     tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_nvfp4_indexer.py     --junitxml=/results/index-kernels.xml || rc=1
python3 -m pytest -q --timeout=180     test/runtime/models/test_minimax_m3.py     test/runtime/test_minimax_m3_fused_qkv_indexer.py     test/runtime/test_attention_model_contract.py     test/runtime/test_cache_setup.py     test/runtime/test_draft_advance_seqlens.py     test/runtime/test_server_args_attention_backends.py     test/runtime/test_torch_memory_saver_adapter.py     --junitxml=/results/runtime.xml || rc=1
python3 -m pytest -v --timeout=240     test/runtime/test_msa_index_cache_memory_saver.py     --junitxml=/results/release-resume.xml || rc=1
python3 - <<'CHECK'
from pathlib import Path
import xml.etree.ElementTree as ET
for path in sorted(Path('/results').glob('*.xml')):
    tree = ET.parse(path)
    cases = tree.findall('.//testcase')
    skipped = tree.findall('.//skipped')
    failures = tree.findall('.//failure') + tree.findall('.//error')
    print(f'{path.name}: {len(cases)} tests; {len(skipped)} skipped; {len(failures)} failed', flush=True)
    assert cases and not failures, path
    if path.name in ('index-kernels.xml', 'release-resume.xml'):
        assert not skipped, path
CHECK
exit "$rc"
