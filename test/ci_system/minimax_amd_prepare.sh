#!/usr/bin/env bash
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

# Reuse the approved workflow unchanged; this branch qualifies Gluon only.
set -euo pipefail
test "$GITHUB_REPOSITORY" = ajith-sirra-amd/tokenspeed
test "$RUNNER_NAME" = tokenspeed-mi355x-01
test "${1:?phase}" = kernels
case "${2:?stage}" in
    setup)
        result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
        mkdir -p "$result_dir"
        python3 test/ci_system/minimax_runner_storage.py --output "$result_dir/runner-storage.json"
        echo "Gluon MXFP8 kernel validation; using the cached tested toolchain"
        ;;
    tests)
        timeout --signal=TERM --kill-after=30 1800 bash test/ci_system/minimax_gluon_validate.sh
        ;;
    *) exit 1 ;;
esac
