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

"""Update Python sources in a disposable image while preserving built extensions."""

import importlib.util
import shutil
from pathlib import Path

for package, relative in (
    ("tokenspeed", "python/tokenspeed"),
    ("tokenspeed_kernel", "tokenspeed-kernel/python/tokenspeed_kernel"),
    ("tokenspeed_kernel_amd", "tokenspeed-kernel-amd/python/tokenspeed_kernel_amd"),
):
    destination = Path(
        next(iter(importlib.util.find_spec(package).submodule_search_locations))
    )
    source = Path("/candidate") / relative
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for bytecode in destination.rglob("*.pyc"):
        bytecode.unlink()
    print(f"Installed {package} Python sources into {destination}", flush=True)
