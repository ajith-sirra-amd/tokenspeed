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

"""Install the exact reviewed Python sources into the disposable container."""

import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

source_root = Path("/candidate")
checkout = Path("/workspace")
engine_spec = importlib.util.spec_from_file_location(
    "engine_cache", source_root / "test/ci_system/engine_cache.py"
)
engine_module = importlib.util.module_from_spec(engine_spec)
engine_spec.loader.exec_module(engine_module)
build_record = json.loads(Path("/opt/ts-minimax-build.json").read_text())
assert (
    engine_module.source_digest(source_root) == build_record["engine_digest"]
), "Native engine sources do not match the validation image"

shutil.copytree(source_root, checkout, dirs_exist_ok=True)
record = {"source": os.environ["PR_SOURCE"], "roots": {}}
for package, relative in (
    ("tokenspeed", "python/tokenspeed"),
    ("tokenspeed_kernel", "tokenspeed-kernel/python/tokenspeed_kernel"),
    ("tokenspeed_kernel_amd", "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd"),
):
    source = source_root / relative
    installed = Path(
        next(iter(importlib.util.find_spec(package).submodule_search_locations))
    )
    for destination in {installed, checkout / relative}:
        shutil.copytree(source, destination, dirs_exist_ok=True)
        for bytecode in destination.rglob("*.pyc"):
            bytecode.unlink()
        for path in source.rglob("*.py"):
            actual = destination / path.relative_to(source)
            assert (
                hashlib.sha256(path.read_bytes()).digest()
                == hashlib.sha256(actual.read_bytes()).digest()
            ), actual
    record["roots"][package] = str(installed)
Path("/results/installed-source.json").write_text(json.dumps(record, indent=2))
print(json.dumps(record), flush=True)
