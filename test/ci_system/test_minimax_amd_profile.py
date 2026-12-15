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
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from minimax_amd_profile import (
    check_profile_started,
    profile_step_budget,
    read_completion_stream,
    read_trace,
    require_pure_windows,
    retain_stage_traces,
    runtime_inventory,
    summarize_forwards,
    summarize_kernels,
)


def test_stream_waits_for_text_and_retains_final_usage():
    messages = [
        {"id": "r1", "choices": [{"text": ""}]},
        {"id": "r1", "choices": [{"text": "a"}]},
        {"id": "r1", "choices": [{"text": "b"}]},
        {
            "id": "r1",
            "choices": [],
            "usage": {"prompt_tokens": 132096, "completion_tokens": 1024},
        },
    ]
    stream = io.BytesIO(
        b"\n".join(b"data: " + json.dumps(m).encode() for m in messages)
        + b"\ndata: [DONE]\n"
    )
    signals = []
    result = read_completion_stream(stream, first_token=lambda: signals.append("text"))
    assert signals == ["text"]
    assert result == {
        "id": "r1",
        "usage": {"prompt_tokens": 132096, "completion_tokens": 1024},
    }


@pytest.mark.parametrize("missing", ["text", "usage", "done"])
def test_stream_rejects_incomplete_capture_requests(missing):
    message = {
        "id": "r1",
        "choices": [{"text": "a"}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
    }
    if missing == "text":
        message["choices"] = []
    if missing == "usage":
        del message["usage"]
    stream = io.BytesIO(
        b"data: "
        + json.dumps(message).encode()
        + (b"\n" if missing == "done" else b"\ndata: [DONE]\n")
    )
    with pytest.raises(ValueError, match="missing generated text, usage, or DONE"):
        read_completion_stream(stream, first_token=lambda: None)


def test_capture_copy_preserves_raw_trace_and_explicit_window(tmp_path):
    source = tmp_path / "capture"
    source.mkdir()
    path = source / "123-TP0.proton.chrome_trace"
    path.write_text('{"traceEvents": []}')
    destination = tmp_path / "traces"
    retain_stage_traces(source, destination, stage="DECODE")
    assert (
        path.read_bytes()
        == (destination / "123-TP0-DECODE.proton.chrome_trace").read_bytes()
    )


@pytest.mark.parametrize(
    "stage,mode,extends",
    [("EXTEND", "DECODE", 0), ("DECODE", "EXTEND", 4), ("DECODE", "MIXED", 1)],
)
def test_profile_rejects_interleaved_batches(stage, mode, extends):
    report = {
        "captures": [
            {
                "stage": stage,
                "forwards": [
                    {"mode": mode, "num_extends": extends, "scheduled_requests": 4}
                ],
            }
        ]
    }
    with pytest.raises(ValueError, match="Interleaved batch"):
        require_pure_windows(report)


def test_profile_accepts_pure_prefill_and_decode_windows():
    require_pure_windows(
        {
            "captures": [
                {
                    "stage": "EXTEND",
                    "forwards": [
                        {"mode": "EXTEND", "num_extends": 4, "scheduled_requests": 4}
                    ],
                },
                {
                    "stage": "DECODE",
                    "forwards": [
                        {"mode": "DECODE", "num_extends": 0, "scheduled_requests": 16}
                    ],
                },
            ]
        }
    )


def test_prefill_wave_retains_overlap_without_claiming_pure_prefill(tmp_path):
    events = [
        forward_event(
            mode="EXTEND", num_extends=1, input_lengths=[1024], prefix_lengths=[131072]
        ),
        forward_event(
            mode="DECODE", num_extends=0, input_lengths=[8], prefix_lengths=[]
        ),
        event("prefill_gemm", "kernel", 1000),
        event("decode_gemm", "kernel", 500),
    ]
    path = cpu_stage_trace(tmp_path, "PREFILL_WAVE", events)
    forwards = summarize_forwards(
        [path], expected_ranks=1, expected_stages=("PREFILL_WAVE",)
    )
    require_pure_windows(forwards)
    assert [f["mode"] for f in forwards["captures"][0]["forwards"]] == [
        "EXTEND",
        "DECODE",
    ]
    kernels = summarize_kernels(
        [path], expected_ranks=1, expected_stages=("PREFILL_WAVE",)
    )
    assert kernels["total_kernel_ms"] == 1.5
    assert kernels["stages"] == ["PREFILL_WAVE"]
    forwards["captures"][0]["stage"] = "EXTEND"
    with pytest.raises(ValueError, match="Interleaved batch"):
        require_pure_windows(forwards)


def test_prefill_wave_requires_actual_prefill_work():
    with pytest.raises(ValueError, match="no prefill work"):
        require_pure_windows(
            {
                "captures": [
                    {
                        "stage": "PREFILL_WAVE",
                        "forwards": [
                            {
                                "mode": "DECODE",
                                "num_extends": 0,
                                "scheduled_requests": 1,
                            }
                        ],
                    }
                ]
            }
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
