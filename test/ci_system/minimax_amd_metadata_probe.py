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

"""Compare fused MSA refresh against the serving copy/copy/fill operations.

One GPU, hot reusable buffers, five alternating rounds. Host submission,
synchronized completion and captured graph time are separate measurements.
This isolates metadata operations; it does not reproduce rank contention or
establish model throughput. Serving selection is unchanged.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from tokenspeed_kernel_amd.ops.gfx950.attention.msa.metadata import (
    launch_gluon_msa_decode_metadata_gfx950,
)


def measure_host(call):
    submitted, completed = [], []
    for _ in range(50):
        torch.cuda.synchronize()
        before = time.perf_counter_ns()
        call()
        after = time.perf_counter_ns()
        torch.cuda.synchronize()
        done = time.perf_counter_ns()
        submitted.append((after - before) / 1000)
        completed.append((done - before) / 1000)
    return statistics.median(submitted), statistics.median(completed)


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(128):
            call()
    return graph


def measure_graph(graph):
    graph.replay()
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    for _ in range(10):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / (10 * 128)


def run_case(batch, pages):
    width = 8
    lengths = torch.arange(batch, device="cuda", dtype=torch.int32) + 131072
    table = torch.randint(
        0, 1_000_000, (batch, pages), device="cuda", dtype=torch.int32
    )
    out_lengths, out_table = torch.empty_like(lengths), torch.empty_like(table)
    scores = torch.empty((batch * width, 1, pages), device="cuda")

    def original():
        out_lengths.copy_(lengths)
        out_table.copy_(table)
        scores.fill_(-float("inf"))

    def fused():
        launch_gluon_msa_decode_metadata_gfx950(
            lengths, table, out_lengths, out_table, scores
        )

    calls = {"torch_copy_copy_fill": original, "gluon_fused": fused}
    graphs = {name: capture(call) for name, call in calls.items()}
    # Check both captured paths with new source values and dirty destinations.
    for name, graph in graphs.items():
        lengths.add_(1)
        table.add_(1)
        out_lengths.zero_()
        out_table.zero_()
        scores.fill_(1)
        graph.replay()
        torch.testing.assert_close(out_lengths, lengths, rtol=0, atol=0)
        torch.testing.assert_close(out_table, table, rtol=0, atol=0)
        if not torch.isneginf(scores).all():
            raise AssertionError(f"{name} did not clear every score")
    samples = {name: [] for name in calls}
    names = list(calls)
    for round_index in range(5):
        for name in names if round_index % 2 == 0 else names[::-1]:
            host, ready = measure_host(calls[name])
            graph = measure_graph(graphs[name])
            samples[name].append(
                {
                    "host_submission_us": host,
                    "synchronized_completion_us": ready,
                    "graph_us": graph,
                }
            )
    medians = {
        name: {key: statistics.median(r[key] for r in rows) for key in rows[0]}
        for name, rows in samples.items()
    }
    return {
        "batch": batch,
        "query_width": width,
        "pages": pages,
        "score_bytes": scores.numel() * scores.element_size(),
        "metadata_read_write_bytes": 2 * (table.numel() + lengths.numel()) * 4,
        "medians": medians,
        "rounds": samples,
        "latency_reduction_percent": {
            key: 100
            * (1 - medians["gluon_fused"][key] / medians["torch_copy_copy_fill"][key])
            for key in medians["gluon_fused"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or "MI355" not in torch.cuda.get_device_name():
        raise RuntimeError("This performance probe requires MI355X")
    report = {
        "source_sha": os.environ["GITHUB_SHA"],
        "gpu": torch.cuda.get_device_name(),
        "scope": __doc__,
        "complete": False,
        "cases": [],
    }
    for pages in (1024, 8192, 8193):
        for batch in (4, 8, 16):
            result = run_case(batch, pages)
            report["cases"].append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(result), flush=True)
    report["complete"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
