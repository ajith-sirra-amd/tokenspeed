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


# The CPU-only download survives GPU jobs, which publish results promptly.
set -euo pipefail
phase=${1:?Pass prepare, kernels, conversion, stack, experts, runtime, smoke, accuracy, benchmark, paths, profile, long_context, agentic_paths, agentic, gemm_check, or gemm_tune}
[[ "$phase" == prepare || "$phase" == kernels || "$phase" == conversion || "$phase" == stack || "$phase" == experts || "$phase" == runtime || "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile || "$phase" == long_context || "$phase" == agentic_paths || "$phase" == agentic || "$phase" == gemm_check || "$phase" == gemm_tune ]]
stage=${2:?Pass setup or tests}
[[ "$stage" == setup || "$stage" == tests ]]
result_dir="$RUNNER_WORKSPACE/.minimax-results/$GITHUB_RUN_ID"
mkdir -p "$result_dir"
if [[ "$phase" == benchmark && "$stage" == setup ]]; then
    # Reupload completed accuracy and failed-profile evidence after DNS errors.
    # This preparation step performs no model execution or GPU allocation.
    python3 -m test.ci_system.minimax_amd_recover \
        --results-root "$RUNNER_WORKSPACE/.minimax-results" --output "$result_dir" \
        --source-run 47999938302 \
        --source-sha 6a7f34b35d5e1843e59265e2b8e0c91769db902d
    python3 -m test.ci_system.minimax_amd_recover \
        --results-root "$RUNNER_WORKSPACE/.minimax-results" --output "$result_dir" \
        --source-run 47994440728 \
        --source-sha e4dbde62706ec55c51453d5aaa54628dade5b025
    python3 - "$result_dir/recovered-47999938302" <<'PY'
import json
import sys
from pathlib import Path
from test.ci_system.minimax_amd_accuracy import validate_report

source = Path(sys.argv[1])
reports = list((source / "gsm8k-full").rglob("results_*.json"))
answers = list((source / "gsm8k-full").rglob("samples_gsm8k_*.jsonl"))
assert len(reports) == len(answers) == 1
with answers[0].open() as stream:
    samples = [json.loads(line) for line in stream]
summary = validate_report(json.loads(reports[0].read_text()), samples)
assert summary == json.loads((source / "accuracy-summary.json").read_text())
assert summary["metrics"]["exact_match,strict-match"]["correct"] >= 1267
assert summary["metrics"]["exact_match,flexible-extract"]["correct"] >= 1266
print(json.dumps({"recovered_accuracy": summary}), flush=True)
PY
    tail -n 160 "$result_dir/recovered-47994440728/smoke.log" \
        "$result_dir/recovered-47994440728/server.log"
fi
if [[ "$phase" == paths && "$stage" == setup ]]; then
    # Retain the failed profiler diagnostics whose artifact upload hit DNS
    # failure; no GPU work or test retry is needed to recover these files.
    python3 - "$RUNNER_WORKSPACE/.minimax-results/47915668565" "$result_dir" <<'PY'
import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

source, output = map(Path, sys.argv[1:])
expected_sha = "a6d8842fbfada275894d9a7b47d811d92b39f09b"
admission = json.loads((source / "host-gpu-admission.json").read_text())
assert admission["source_sha"] == expected_sha and admission["passed"]
destination = output / "recovered-profiler-47915668565"
destination.mkdir()
manifest = {}
for name in ("host-gpu-admission.json", "kernel-results.json", "runtime-profiler.log", "runtime-profiler.xml"):
    path = source / name
    shutil.copyfile(path, destination / name)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == digest
    manifest[name] = digest
failures = [
    {"test": case.attrib["name"], "message": failure.attrib.get("message", ""),
     "traceback": failure.text}
    for case in ET.parse(source / "runtime-profiler.xml").iter("testcase")
    for failure in case.findall("failure")
]
report = {"source_run": 47915668565, "source_sha": expected_sha,
          "files": manifest, "failures": failures}
(output / "recovered-profiler-report.json").write_text(json.dumps(report, indent=2) + "\n")
for failure in failures:
    print(json.dumps({"recovered_profiler_failure": failure}), flush=True)
PY
fi
image=${MINIMAX_IMAGE:-lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950}
{
    printf 'Resolving selected image: %s\n' "$image"
    if ! docker image inspect "$image" >/dev/null 2>&1; then
        # Runner image cleanup may remove a previously validated local tag.
        # Fetch the explicitly selected reference; never substitute a stack.
        timeout 1200 docker pull "$image"
    fi
    docker image inspect "$image" --format '{{.Id}} {{json .RepoDigests}}'
} 2>&1 | tee "$result_dir/image-setup.log"
image_id=$(docker image inspect "$image" --format '{{.Id}}')
docker image inspect "$image_id" --format '{{json .RepoDigests}}' > "$result_dir/base-image-digests.json"
base_image_id="$image_id"
if [[ "$phase" == runtime || "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile || "$phase" == long_context || "$phase" == agentic_paths || "$phase" == agentic ]]; then
    # Add CPU build headers without replacing the selected ROCm/Torch stack.
    read -r dockerfile_hash _ < <(sha256sum test/ci_system/minimax_amd_runtime.Dockerfile)
    source_image="ts-minimax-source:${base_image_id#sha256:}"
    runtime_image="ts-minimax-runtime-base:${base_image_id#sha256:}-${dockerfile_hash:0:12}"
    if ! docker image inspect "$runtime_image" >/dev/null 2>&1; then
        docker tag "$base_image_id" "$source_image"
        docker build --pull=false --build-arg "BASE_IMAGE=$source_image" \
            --label "tokenspeed.minimax.base-image=$base_image_id" \
            --tag "$runtime_image" - < test/ci_system/minimax_amd_runtime.Dockerfile
    fi
    [[ "$(docker image inspect "$runtime_image" --format '{{index .Config.Labels "tokenspeed.minimax.base-image"}}')" == "$base_image_id" ]]
    printf '%s\n' "$base_image_id" > "$result_dir/runtime-base-image-id.txt"
    image_id=$(docker image inspect "$runtime_image" --format '{{.Id}}')
fi
docker image inspect "$image_id" --format '{{json .RepoDigests}}' > "$result_dir/image-digests.json"
printf '%s\n' "$image_id" > "$result_dir/image-id.txt"
revision=ce7f4df87d2e05262f5775f373dac4772f134041
download_name="ts-minimax-download-${revision:0:12}"
download_dir="$HF_HUB_CACHE/.tokenspeed-minimax-$revision"
kernel_name="ts-minimax-kernels-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
cleanup() {
    docker rm -f "$kernel_name" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
common=(--user "$(id -u):$(id -g)"
    --mount "type=bind,src=$GITHUB_WORKSPACE,dst=/workspace,readonly"
    --mount "type=bind,src=$result_dir,dst=/results"
    --workdir /workspace
    -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple
    -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache
    -e XDG_CACHE_HOME=/tmp/xdg-cache)
if [[ "$stage" == setup ]]; then
    docker run --rm "${common[@]}" --entrypoint python3 "$image_id" \
        test/ci_system/minimax_amd_checkpoint.py inspect --output /results/environment.json
fi

if [[ "$phase" == stack ]]; then
    while IFS= read -r candidate; do
        short_id=${candidate#sha256:}
        docker run --rm "${common[@]}" --entrypoint python3 "$candidate" \
            test/ci_system/minimax_amd_checkpoint.py inspect \
            --output "/results/stack-${short_id:0:12}.json"
    done < <(docker image ls --filter "reference=vllm/*" --format '{{.ID}}' | sort -u)
    exit 0
fi

if [[ "$phase" == prepare && "$stage" == setup ]]; then
    if docker container inspect "$download_name" >/dev/null 2>&1; then
        owner=$(docker inspect "$download_name" --format '{{index .Config.Labels "tokenspeed.minimax.revision"}}')
        [[ "$owner" == "$revision" ]] || { echo 'Download container ownership mismatch'; exit 1; }
        state=$(docker inspect "$download_name" --format '{{.State.Status}} {{.State.ExitCode}}')
        if [[ "$state" == exited* && "$state" != 'exited 0' ]]; then
            docker logs "$download_name" > "$result_dir/previous-download.log" 2>&1
            docker rm "$download_name"
        fi
    fi
    if ! docker container inspect "$download_name" >/dev/null 2>&1; then
        mkdir -p "$download_dir"
        cp test/ci_system/minimax_amd_checkpoint.py "$download_dir/download.py"
        docker run --detach --name "$download_name" \
            --label "tokenspeed.minimax.revision=$revision" \
            --user "$(id -u):$(id -g)" \
            --mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE" \
            --workdir "$download_dir" -e HF_HUB_CACHE -e HF_HOME=/tmp/hf-metadata \
            -e PYTHONUNBUFFERED=1 -e PIP_INDEX_URL=https://pypi.org/simple \
            -e PIP_RETRIES=1 -e PIP_TIMEOUT=30 -e PIP_CACHE_DIR=/tmp/pip-cache \
            --entrypoint timeout "$image_id" 10800 bash -ec '
            python3 -m venv --system-site-packages /tmp/download-env
            source /tmp/download-env/bin/activate
            python -m pip install "huggingface_hub>=1.0,<2"
            python download.py download --cache-dir "$HF_HUB_CACHE" --output checkpoint.json
        '
    fi
fi

download_status() {
    if docker container inspect "$download_name" >/dev/null 2>&1; then
        docker inspect "$download_name" --format '{{json .State}}' > "$result_dir/download-state.json"
        docker logs --tail 12 "$download_name" > "$result_dir/download-tail.log" 2>&1
        cat "$result_dir/download-state.json" "$result_dir/download-tail.log"
    fi
    if [[ -f "$download_dir/checkpoint.json" ]]; then
        cp "$download_dir/checkpoint.json" "$result_dir/checkpoint.json"
    fi
}

# The runtime layer adds CPU headers only; reuse its exact GPU base environment.
environment_dir="$RUNNER_WORKSPACE/.minimax-env-${base_image_id#sha256:}"
mkdir -p "$environment_dir"
source_mount=()
if [[ "$phase" == runtime || "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile || "$phase" == long_context || "$phase" == agentic_paths || "$phase" == agentic ]]; then
    snapshot_dir="$environment_dir/source-$GITHUB_SHA"
    mkdir -p "$snapshot_dir"
    git archive HEAD | tar -xf - -C "$snapshot_dir"
    source_mount=(--mount "type=bind,src=$snapshot_dir,dst=/runtime-src")
fi
if [[ "$phase" == smoke || "$phase" == accuracy || "$phase" == benchmark || "$phase" == paths || "$phase" == profile || "$phase" == long_context || "$phase" == agentic_paths || "$phase" == agentic ]]; then
    source_mount+=(--mount "type=bind,src=$HF_HUB_CACHE,dst=$HF_HUB_CACHE,readonly")
    # The staged writable cache may retain symlinks to verified source blobs.
    if [[ "$MINIMAX_HARDWARE" == MI350X && "$HF_HUB_CACHE" != /data/hf_cache/hub ]]; then
        source_mount+=(--mount "type=bind,src=/data/hf_cache/hub,dst=/data/hf_cache/hub,readonly")
    fi
fi
groups=()
devices=()
if [[ "$stage" == tests ]]; then
    # All experiments using this harness share the host lock. Process telemetry
    # also excludes workloads launched outside this harness.
    exec {minimax_gpu_lock}>/tmp/tokenspeed-minimax-gpu.lock
    flock -n "$minimax_gpu_lock"
    python3 test/ci_system/minimax_amd_host_admission.py \
        --output "$result_dir/host-gpu-admission.json" --wait-seconds 900
    for device in /dev/kfd /dev/dri/renderD*; do
        groups+=(--group-add "$(stat -c %g "$device")")
    done
    devices=(--device /dev/kfd --device /dev/dri --shm-size 16g)
fi
log_file="$result_dir/$stage.log"
docker run --rm "${common[@]}" "${groups[@]}" --name "$kernel_name" \
    "${devices[@]}" "${source_mount[@]}" \
    --mount "type=bind,src=$environment_dir,dst=/runner-env" \
    -e BRINGUP_PHASE="$phase" -e BRINGUP_STAGE="$stage" -e GITHUB_SHA -e HF_HUB_CACHE \
    -e MINIMAX_MODEL_PATH -e MINIMAX_HARDWARE \
    -e MINIMAX_EXECUTION_MODE -e MINIMAX_BENCHMARK_CONCURRENCIES \
    -e MINIMAX_TP -e MINIMAX_DECODING -e MINIMAX_PREFILL_CHUNK_SIZE -e MINIMAX_HOST_CACHE_IO \
    -e AITER_JIT_DIR=/runner-env/aiter-jit \
    -e AITER_ROOT_DIR=/runner-env/aiter-cpp \
    -e FLYDSL_RUNTIME_CACHE_DIR=/runner-env/flydsl-cache \
    -e AITER_FLYDSL_FORCE_REDUCE=1 \
    -e TRITON_CACHE_DIR=/runner-env/triton-cache \
    -e TORCH_EXTENSIONS_DIR=/runner-env/torch-extensions \
    -e PYTHONPATH=/workspace/tokenspeed-kernel/python:/workspace/tokenspeed-kernel-amd/python \
    --entrypoint bash "$image_id" -ec '
    if [[ "$BRINGUP_STAGE" == setup ]]; then
        # A nested venv inherits base Python, not the image venv containing Torch.
        python3 -c "import site; print(chr(10).join(site.getsitepackages()))" > /tmp/image-sites
        if [[ ! -x /runner-env/kernel/bin/python ]]; then
            python3 -m venv --system-site-packages /runner-env/kernel
        fi
        site_dir=$(/runner-env/kernel/bin/python -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
        cp /tmp/image-sites "$site_dir/image-stack.pth"
    fi
    source /runner-env/kernel/bin/activate
    python -c "import torch; print(\"Inherited Torch:\", torch.__version__, torch.version.hip)"
    if [[ "$BRINGUP_STAGE" == setup ]]; then
        export PIP_CACHE_DIR=/runner-env/pip-cache
        timeout 1200 python -m pip install "pytest>=9" packaging psutil einops \
            "tokenspeed-triton>=3.9.10.post20261028" \
            "tokenspeed-proton>=3.9.10.post20261028" \
            "tokenspeed-iris==0.0.0.post20261031"
        # PyPI wheels are CUDA builds. 0.0.10 also fixes ROCm library discovery.
        TMS_PLATFORM=hip timeout 1200 python -m pip install \
            --no-binary torch_memory_saver "torch_memory_saver==0.0.10"
        python -c "from torch_memory_saver.utils import get_binary_path_from_package; print(get_binary_path_from_package(\"torch_memory_saver_hook_mode_preload\"))"
        saver_binary=$(python -c "from torch_memory_saver.utils import get_binary_path_from_package; print(get_binary_path_from_package(\"torch_memory_saver_hook_mode_preload\"))")
        ldd "$saver_binary" > /results/memory-saver-libraries.txt
        python -m pip freeze > /results/kernel-packages.txt
        python -m pytest -q test/ci_system/test_minimax_amd_gpu_admission.py test/ci_system/test_minimax_amd_host_admission.py
        if [[ "$BRINGUP_PHASE" == runtime || "$BRINGUP_PHASE" == smoke || "$BRINGUP_PHASE" == accuracy || "$BRINGUP_PHASE" == benchmark || "$BRINGUP_PHASE" == paths || "$BRINGUP_PHASE" == profile || "$BRINGUP_PHASE" == long_context || "$BRINGUP_PHASE" == agentic_paths || "$BRINGUP_PHASE" == agentic ]]; then
            timeout 3000 bash test/ci_system/minimax_amd_install_runtime.sh
        fi
        if [[ "$BRINGUP_PHASE" == benchmark ]]; then
            python3 -m venv /runner-env/evalscope
            timeout 600 /runner-env/evalscope/bin/python -m pip install "evalscope[perf]==1.15.1"
            /runner-env/evalscope/bin/python -m pip freeze > /results/client-packages.txt
            /runner-env/evalscope/bin/evalscope perf --help > /results/client-help.txt
        fi
        if [[ "$BRINGUP_PHASE" == agentic ]]; then
            python3 -m venv /runner-env/agentx/client
            PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple PIP_EXTRA_INDEX_URL= \
                timeout 900 /runner-env/agentx/client/bin/python -m pip install "agentx-harness==1.0.14"
            /runner-env/agentx/client/bin/python -m pip freeze > /results/client-packages.txt
            /runner-env/agentx/client/bin/agentx profile --help > /results/client-help.txt
            HF_HOME=/runner-env/agentx/hf HF_HUB_CACHE=/runner-env/agentx/hf/hub \
                HF_DATASETS_CACHE=/runner-env/agentx/hf/datasets \
                AIPERF_DATASET_MMAP_CACHE_DIR=/runner-env/agentx/dataset-mmap \
                AIPERF_DATASET_MMAP_BASE_PATH=/runner-env/agentx/mmap \
                timeout 2400 /runner-env/agentx/client/bin/python -m test.ci_system.minimax_amd_agentx --prepare --output /results
        fi
        if [[ "$BRINGUP_PHASE" == accuracy ]]; then
            timeout 1200 python -m test.ci_system.minimax_amd_accuracy --prepare --output /results
        fi
        exit 0
    fi
    python -m test.ci_system.minimax_amd_gpu_tests --output /results --phase "$BRINGUP_PHASE" --idle-wait-seconds 900
' > "$log_file" 2>&1 &
kernel_pid=$!

next_heartbeat=0
while kill -0 "$kernel_pid" 2>/dev/null; do
    if (( SECONDS >= next_heartbeat )); then
        date -u "+%Y-%m-%dT%H:%M:%SZ MiniMax $phase / $stage active"
        tail -n 8 "$log_file"
        if [[ "$stage" == tests ]]; then
            rocm-smi --showuse --showmeminfo vram --json | tee -a "$result_dir/gpu-activity.jsonl"
            for suite_log in "$result_dir"/*.log; do
                [[ "$suite_log" == "$log_file" || "$suite_log" == "$result_dir/setup.log" ]] && continue
                tail -n 3 -v "$suite_log"
            done
        fi
        download_status
        next_heartbeat=$((SECONDS + 120))
    fi
    sleep 10
done
kernel_rc=0
wait "$kernel_pid" || kernel_rc=$?
download_status
tail -n 30 "$log_file"
printf '%s_exit=%s; download readiness is recorded separately\n' "$stage" "$kernel_rc"
exit "$kernel_rc"
