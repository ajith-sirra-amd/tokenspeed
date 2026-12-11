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

"""Only actual device kernel events can contribute to the profile summary."""

import gzip
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from minimax_amd_profile import (
    check_profile_started,
    collect_stage_traces,
    profile_step_budget,
    read_trace,
    require_separate_stages,
    runtime_inventory,
    stream_profile_request,
    summarize_forwards,
    summarize_kernels,
    wait_for_decode_wave,
)


@pytest.mark.parametrize(
    "concurrency,chunk,expected",
    [(1, 2048, 1), (16, 2048, 8), (16, 512, 12), (64, 2048, 12)],
)
def test_profile_budget_fits_one_wave(concurrency, chunk, expected):
    assert (
        profile_step_budget(
            concurrency=concurrency,
            new_tokens=1024,
            prefill_chunk_size=chunk,
            max_steps=12,
        )
        == expected
    )


@pytest.mark.parametrize(
    "field", ["concurrency", "new_tokens", "prefill_chunk_size", "max_steps"]
)
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_profile_budget_rejects_invalid_dimensions(field, value):
    dimensions = dict(
        concurrency=16, new_tokens=1024, prefill_chunk_size=2048, max_steps=12
    )
    dimensions[field] = value
    with pytest.raises(ValueError, match="positive integers"):
        profile_step_budget(**dimensions)


def test_profile_start_accepts_the_gateway_engine_acknowledgement():
    check_profile_started(
        {"status": "success", "total_workers": 1, "workers_profiled": 1}
    )


@pytest.mark.parametrize(
    "response",
    [
        {"status": "error", "total_workers": 0, "workers_profiled": 0},
        {
            "status": "partial_success",
            "total_workers": 1,
            "workers_profiled": 0,
            "successful": [],
            "failed": [{"worker": "engine", "error": "rejected"}],
        },
        {"status": "success", "total_workers": 2, "workers_profiled": 2},
    ],
)
def test_profile_start_rejects_missing_failed_or_extra_engines(response):
    with pytest.raises(RuntimeError, match="did not start"):
        check_profile_started(response)


def trace(root: Path, rank: int, events: list[dict]) -> Path:
    p = root / f"minimax-TP{rank}.trace.json.gz"
    with gzip.open(p, "wt") as file:
        json.dump({"traceEvents": events}, file)
    return p


def event(name, category, duration):
    return {"name": name, "cat": category, "ph": "X", "dur": duration}


def test_summary_combines_ranks_and_excludes_cpu_and_copies(tmp_path):
    paths = [
        trace(
            tmp_path,
            0,
            [
                event("gemm", "kernel", 1000),
                event("CPU GEMM wrapper", "cpu_op", 90000),
                event("copy", "gpu_memcpy", 4000),
            ],
        ),
        trace(
            tmp_path,
            1,
            [event("gemm", "kernel", 2000), event("attention", "kernel", 1000)],
        ),
    ]
    result = summarize_kernels(paths, expected_ranks=2, expected_stages=("",))
    assert result["total_kernel_ms"] == 4
    assert result["top_10"][0] == {
        "kernel": "gemm",
        "calls": 2,
        "total_ms": 3,
        "mean_us": 1500,
        "percent_kernel_time": 75,
    }
    assert len(result["all_kernels"]) == 2


def test_cpu_only_capture_is_rejected(tmp_path):
    path = trace(tmp_path, 0, [event("aten::mm", "cpu_op", 1000)])
    with pytest.raises(ValueError, match="No GPU kernel events"):
        summarize_kernels([path], expected_ranks=1, expected_stages=("",))


def test_proton_trace_counts_device_kernels_and_excludes_host_scopes(tmp_path):
    path = tmp_path / "minimax-TP0-DECODE.proton.chrome_trace"
    path.write_text(
        json.dumps(
            {
                "displayTimeUnit": "us",
                "traceEvents": [
                    event("gemm", "kernel", 1250),
                    event("launch", "scope", 90000),
                    event("copy", "gpu_memcpy", 4000),
                ],
            }
        )
    )
    report = summarize_kernels([path], expected_ranks=1, expected_stages=("DECODE",))
    assert report["total_kernel_ms"] == 1.25
    assert report["top_10"][0]["kernel"] == "gemm"
    assert report["top_10"][0]["percent_kernel_time"] == 100
    assert len(report["all_kernels"]) == 1


def test_proton_host_scopes_do_not_satisfy_gpu_capture(tmp_path):
    path = tmp_path / "minimax-TP0-DECODE.proton.chrome_trace"
    path.write_text(json.dumps({"traceEvents": [event("gemm", "scope", 1250)]}))
    with pytest.raises(ValueError, match="No GPU kernel events"):
        summarize_kernels([path], expected_ranks=1, expected_stages=("DECODE",))


def broken_annotation_trace(root: Path, extra_event: dict) -> Path:
    path = root / "minimax-TP0.trace.json.gz"
    raw = (
        '{"traceEvents":[{\n'
        '"name": "tokenspeed.forward.v1:{"mode":"DECODE"}",\n'
        '"cat":"user_annotation","ph":"X","dur":10000},'
        + json.dumps(extra_event)
        + "]}"
    )
    with gzip.open(path, "wt") as file:
        file.write(raw)
    return path


def test_annotation_repair_preserves_raw_trace_and_kernel_measurements(tmp_path):
    path = broken_annotation_trace(tmp_path, event("gemm", "kernel", 1000))
    original = path.read_bytes()
    events, count = read_trace(path)
    assert count == 1
    assert events[0]["name"] == 'tokenspeed.forward.v1:{"mode":"DECODE"}'
    assert path.read_bytes() == original
    with gzip.open(path.parent / "repaired" / path.name, "rt") as file:
        assert json.load(file)["traceEvents"] == events
    summary = summarize_kernels([path], expected_ranks=1, expected_stages=("",))
    assert summary["total_kernel_ms"] == 1
    assert summary["repaired_annotation_counts"] == {path.name: 1}


def test_annotation_repair_does_not_accept_cpu_only_trace(tmp_path):
    path = broken_annotation_trace(tmp_path, event("aten::mm", "cpu_op", 1000))
    with pytest.raises(ValueError, match="No GPU kernel events"):
        summarize_kernels([path], expected_ranks=1, expected_stages=("",))


def test_unrelated_trace_corruption_is_not_repaired(tmp_path):
    path = broken_annotation_trace(tmp_path, event("gemm", "kernel", 1000))
    with gzip.open(path, "rt") as file:
        raw = file.read()
    with gzip.open(path, "wt") as file:
        file.write(raw[:-1])
    with pytest.raises(json.JSONDecodeError):
        read_trace(path)
    assert not (path.parent / "repaired").exists()


def test_missing_rank_is_rejected(tmp_path):
    path = trace(tmp_path, 0, [event("gemm", "kernel", 1000)])
    with pytest.raises(ValueError, match="Expected TP ranks"):
        summarize_kernels([path], expected_ranks=2, expected_stages=("",))


def test_duplicate_rank_is_rejected(tmp_path):
    path = trace(tmp_path, 0, [event("gemm", "kernel", 1000)])
    with pytest.raises(ValueError, match="duplicate TP trace"):
        summarize_kernels([path, path], expected_ranks=2, expected_stages=("",))


def test_stage_capture_requires_prefill_and_decode_for_every_rank(tmp_path):
    path = trace(tmp_path, 0, [event("gemm", "kernel", 1000)])
    prefill = path.with_name("minimax-TP0-EXTEND.trace.json.gz")
    path.rename(prefill)
    with pytest.raises(ValueError, match="Expected TP ranks and stages"):
        summarize_kernels(
            [prefill], expected_ranks=1, expected_stages=("EXTEND", "DECODE")
        )
    decode = tmp_path / "minimax-TP0-DECODE.trace.json.gz"
    decode.write_bytes(prefill.read_bytes())
    summary = summarize_kernels(
        [prefill, decode], expected_ranks=1, expected_stages=("EXTEND", "DECODE")
    )
    assert summary["total_kernel_ms"] == 2
    assert summary["tp_ranks"] == [0]


def test_runtime_inventory_keeps_only_profiler_settings():
    environment = {
        **os.environ,
        "HSA_TOOLS_DISABLE_REGISTER": "0",
        "UNRELATED_SECRET": "excluded",
    }
    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"],
        stdin=subprocess.PIPE,
        env=environment,
    )
    try:
        records = runtime_inventory()
        record = next(item for item in records if item["pid"] == child.pid)
        assert record["environment"]["HSA_TOOLS_DISABLE_REGISTER"] == "0"
        assert "UNRELATED_SECRET" not in record["environment"]
        assert "excluded" not in json.dumps(record)
    finally:
        child.communicate(timeout=10)


def forward_event(*, mode, num_extends, input_lengths, prefix_lengths):
    metadata = {
        "mode": mode,
        "num_extends": num_extends,
        "request_ids": [f"request-{i}" for i in range(len(input_lengths))],
        "input_lengths": input_lengths,
        "prefill_lengths": [132096] * len(input_lengths),
        "extend_prefix_lens": prefix_lengths,
    }
    return {
        **event(f"tokenspeed.forward.v1:{json.dumps(metadata)}", "user_annotation", 9),
        "ts": 100,
    }


def cpu_stage_trace(root, stage, events):
    path = trace(root, 0, events)
    stage_path = root / f"minimax-TP0-{stage}.trace.json.gz"
    path.rename(stage_path)
    return stage_path


def test_cpu_annotations_preserve_real_scheduled_batches_and_exclude_other_spans(
    tmp_path,
):
    paths = [
        cpu_stage_trace(
            tmp_path,
            "EXTEND",
            [
                forward_event(
                    mode="EXTEND",
                    num_extends=1,
                    input_lengths=[1024],
                    prefix_lengths=[131072],
                )
            ],
        ),
        cpu_stage_trace(
            tmp_path,
            "DECODE",
            [
                event("gemm", "kernel", 1000),
                event("aten::empty", "cpu_op", 2000),
                forward_event(
                    mode="DECODE",
                    num_extends=0,
                    input_lengths=[1, 1],
                    prefix_lengths=[],
                ),
            ],
        ),
    ]
    summary = summarize_forwards(
        paths, expected_ranks=1, expected_stages=("EXTEND", "DECODE")
    )
    decode, prefill = summary["captures"]
    assert len(decode["forwards"]) == len(prefill["forwards"]) == 1
    assert decode["forwards"][0]["scheduled_requests"] == 2
    assert decode["forwards"][0]["input_lengths"] == [1, 1]
    assert prefill["forwards"][0]["extend_prefix_lens"] == [131072]
    # A CPU annotation can never satisfy the independent GPU evidence gate.
    with pytest.raises(ValueError, match="No GPU kernel events"):
        summarize_kernels([paths[0]], expected_ranks=1, expected_stages=("EXTEND",))


def test_forward_capture_rejects_missing_rank_duplicate_and_missing_annotations(
    tmp_path,
):
    path = cpu_stage_trace(tmp_path, "DECODE", [event("aten::mm", "cpu_op", 500)])
    with pytest.raises(ValueError, match="No DECODE forward annotations"):
        summarize_forwards([path], expected_ranks=1, expected_stages=("DECODE",))
    path = cpu_stage_trace(
        tmp_path,
        "DECODE",
        [
            forward_event(
                mode="DECODE", num_extends=0, input_lengths=[1], prefix_lengths=[]
            )
        ],
    )
    with pytest.raises(ValueError, match="Expected CPU ranks"):
        summarize_forwards([path], expected_ranks=2, expected_stages=("DECODE",))
    with pytest.raises(ValueError, match="duplicate CPU trace"):
        summarize_forwards([path, path], expected_ranks=1, expected_stages=("DECODE",))


def test_forward_capture_rejects_inconsistent_batch_vectors(tmp_path):
    path = cpu_stage_trace(
        tmp_path,
        "EXTEND",
        [
            forward_event(
                mode="EXTEND", num_extends=1, input_lengths=[1024], prefix_lengths=[]
            )
        ],
    )
    with pytest.raises(ValueError, match="Invalid extend_prefix_lens"):
        summarize_forwards([path], expected_ranks=1, expected_stages=("EXTEND",))


def test_prefill_capture_preserves_mixed_prefill_decode_batches(tmp_path):
    path = cpu_stage_trace(
        tmp_path,
        "EXTEND",
        [
            forward_event(
                mode="MIXED",
                num_extends=1,
                input_lengths=[1024, 1],
                prefix_lengths=[131072],
            )
        ],
    )
    summary = summarize_forwards([path], expected_ranks=1, expected_stages=("EXTEND",))
    batch = summary["captures"][0]["forwards"][0]
    assert batch["mode"] == "MIXED"
    assert batch["scheduled_requests"] == 2
    assert batch["num_extends"] == 1


@pytest.mark.parametrize("wrong_mode", ["DECODE", "MIXED"])
def test_separate_windows_reject_interleaved_prefill(tmp_path, wrong_mode):
    path = cpu_stage_trace(
        tmp_path,
        "EXTEND",
        [
            forward_event(
                mode="EXTEND", num_extends=1, input_lengths=[1], prefix_lengths=[131072]
            ),
            forward_event(
                mode=wrong_mode, num_extends=0, input_lengths=[1], prefix_lengths=[]
            ),
        ],
    )
    summary = summarize_forwards([path], expected_ranks=1, expected_stages=("EXTEND",))
    with pytest.raises(ValueError, match="Interleaved"):
        require_separate_stages(summary, concurrency=16)


@pytest.mark.parametrize("batch", [1, 15, 16])
def test_decode_capture_requires_actual_full_concurrency(tmp_path, batch):
    path = cpu_stage_trace(
        tmp_path,
        "DECODE",
        [
            forward_event(
                mode="DECODE",
                num_extends=0,
                input_lengths=[4] * batch,
                prefix_lengths=[],
            )
        ],
    )
    summary = summarize_forwards([path], expected_ranks=1, expected_stages=("DECODE",))
    if batch == 16:
        require_separate_stages(summary, concurrency=16)
    else:
        with pytest.raises(ValueError, match="preserve C16"):
            require_separate_stages(summary, concurrency=16)


def test_collect_separate_traces_preserves_raw_and_rejects_overwrites(tmp_path):
    raw, dest = tmp_path / "raw", tmp_path / "traces"
    raw.mkdir()
    dest.mkdir()
    for suffix in (".trace.json.gz", ".proton.chrome_trace"):
        path = raw / f"capture-TP0{suffix}"
        path.write_bytes(b"raw capture bytes")
    collect_stage_traces(raw, dest, stage="DECODE", tp=1)
    assert len(list(raw.iterdir())) == 2
    assert all(p.read_bytes() == b"raw capture bytes" for p in dest.iterdir())
    assert {p.name for p in dest.iterdir()} == {
        "capture-TP0-DECODE.trace.json.gz",
        "capture-TP0-DECODE.proton.chrome_trace",
    }
    with pytest.raises(ValueError, match="overwrite"):
        collect_stage_traces(raw, dest, stage="DECODE", tp=1)


def test_decode_readiness_rejects_failed_or_retired_requests():
    started = threading.Event()
    started.set()
    failed = Future()
    failed.set_exception(RuntimeError("server error"))
    with pytest.raises(RuntimeError, match="server error"):
        wait_for_decode_wave([failed], [started], timeout=1)
    retired = Future()
    retired.set_result({})
    with pytest.raises(ValueError, match="finished before"):
        wait_for_decode_wave([retired], [started], timeout=1)
    with pytest.raises(TimeoutError, match="did not produce content"):
        wait_for_decode_wave([Future()], [threading.Event()], timeout=0)


def test_stream_content_barrier_and_final_usage_over_http():
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"text":"hello"}]}\n\n')
            self.wfile.flush()
            if not release.wait(5):
                return
            result = {
                "choices": [{"finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": len(body["prompt"]),
                    "completion_tokens": body["max_tokens"],
                },
            }
            self.wfile.write(f"data: {json.dumps(result)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            ready = [threading.Event(), threading.Event()]
            futures = [
                pool.submit(
                    stream_profile_request,
                    f"http://127.0.0.1:{server.server_port}",
                    [1, 2, 3],
                    512,
                    event,
                )
                for event in ready
            ]
            try:
                wait_for_decode_wave(futures, ready, timeout=3)
                assert all(event.is_set() for event in ready)
                assert not any(future.done() for future in futures)
            finally:
                release.set()
            assert all(
                future.result()["usage"]["completion_tokens"] == 512
                for future in futures
            )
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join()
