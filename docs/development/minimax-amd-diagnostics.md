# MiniMax AMD execution diagnostics

The manual MiniMax AMD validation workflow accepts `decoding=target` or
`decoding=dspark`. DSpark uses the pinned checkpoint's `dspark/` directory,
three draft tokens, and greedy target verification. The same serving harness
can exercise eager, decode-graph, and prefill-and-decode-graph execution.

Start with the short `smoke` check. After generation and the three chat answers
pass, use `paths` to check repeated prefixes, streaming, mixed request lengths,
cancellation, and later generation. `profile` captures a short prefill/decode
sample; require actual GPU kernel events before interpreting kernel rankings.

DSpark reports actual draft, accepted-draft, and verification-round counters.
Mean accepted length includes one target bonus token per verification round.
Zero acceptance remains visible as a valid diagnostic result. No synthetic
acceptance is configured. A passed execution check does not establish output
parity, accuracy, or a performance improvement: those need separate validation
against target-only execution and a controlled benchmark.

Keep the target checkpoint, container digest, TP size, precision, execution
mode, and client workload fixed when comparing changes. Save the resolved
server command and raw metrics with each result. The workflow checks GPU
availability before loading the model and removes only its own container.

GPU admission first takes a host lock shared by this harness, then records
host process, utilization and VRAM telemetry without creating a GPU context.
Every device must report no running processes and zero activity. Unknown
telemetry or more than 16 GiB of resident memory prevents admission. The earlier
8 GiB bound falsely rejected idle hosts retaining approximately 8–10 GiB after
completed tests, with no processes and unchanged activity counters across
15 minutes. Memory alone never establishes idleness: both process and activity
checks remain mandatory, and this harness does not reset GPUs to reclaim it.
The container requires this report to match its source commit and be at most
120 seconds old. Its memory check allows the observed idle reservation plus
2 GiB for context initialization. This avoids mistaking retained driver memory
for an active model while still rejecting substantial allocation growth.
The lock coordinates this harness only; it does not lock other applications.
Preserve `host-gpu-admission.json` alongside the container GPU inventory.

The gateway wheel is pinned by filename and SHA256. A matching cached file is
verified before contacting PyPI, so repeated runs do not require a metadata
lookup. Missing or corrupt files still require a successful download and hash
verification; network failures remain visible.

The small profiler probe compares eager launches with HIP graph replay in
fresh processes, with and without main-thread collector initialization.
It checks graph outputs numerically before capture. Device events from the
Torch event API can include GPU annotations; count only trace events with
`cat=kernel` when reporting the number of GPU kernels.

The `long_context` phase checks synthetic passkey retrieval at 32K, 128K and
256K input tokens, with the key near the start, middle and end. A repeated
256K prompt must also reuse at least 90% of its prefix. The server advertises
a 512K context limit, while these initial checks retain the existing bounded
655,360-token device cache. This is a prerequisite check for longer replay;
it does not establish support for every 1M request or agentic throughput.
Both forward-path runtime guards remain enabled.


### Native MXFP8 decode tile exploration

`gemm_check` validates candidate launch settings against a dequantized FP32
reference, including three graph replays with changed activations and split-K
counter reset checks. `gemm_tune` adds five timing rounds over graph-replayed
rotating weights with at least 512 MiB of distinct weight addresses. These
experiments call the existing kernel directly and do not change serving dispatch.

The four shapes come from the checkpoint's fused QKV/index projection, attention
output, shared gate/up, and shared down projections, with TP4 or TP8 partitioning.
The measured row counts are 32 and 256, covering full four-token verification
batches at C8 and C64. Other scheduler batch sizes and the dense draft FFN are
outside this initial sweep. Preserve `gemm-results.json` and its individual timing
samples; an isolated kernel improvement still needs serving and accuracy checks.
Use `gemm_check` on MI350X, then `gemm_tune` on MI355X for performance decisions.

The selected native UE8M0 settings now cover the 32- and 256-row buckets of
these four TP4 shapes. The shared gate/up shape also serves TP8's QKV/index
projection. Other buckets retain their existing settings. FP32 K128-scale
dispatch has a separate table and does not inherit these new entries.
`gemm_check` first runs the decode regression suite: bucket boundaries,
changing-input graph replay, compilation reuse, both scale contracts, and
repeated memory release/resume after scratch growth. That lifecycle test
computes its independent reference on CPU snapshots so a GPU BLAS workspace
cannot be mistaken for retained kernel state. It still requires zero ordinary
allocator bytes after release and restored pointers, input data and results.
Its JUnit report and
log accompany the isolated candidate results. Fresh TP4/TP8 serving checks,
full GSM8K and a serving benchmark are still required to establish a gain.


### Million-token and Host L2 validation

`agentic_paths` uses three different million-token archives with the passkey near
10%, 50% and 90% of the input. Their early prefixes differ, so their combined
cache footprint exceeds the 2,097,152-token device pool. Repeating the first
archive must still return the correct answer, with at least 90% total prefix
reuse and at least 75% host-prefix hits, measured from server counter deltas.

This configuration sets a 1,048,576-token context limit, 128 sequence slots with
matching graph capture capacity, and Host L2 at four times the device block
count using direct transfers and write-through publication. Ratio-based host
allocation respects the runtime's per-rank host-memory budget; inspect its
resolved allocation and any cap in the server log. All four requests check the
reported prompt length for truncation. JIT and data-plane sync guards remain
enabled. This is a prerequisite for full-context replay, not an agentic
throughput measurement or a comprehensive retrieval evaluation.

### Stock AgentX replay

After million-token retrieval and Host L2 checks pass, `agentic` runs the stock
`agentx-harness==1.0.14` executable at C64 with a 3,600-second measurement window.
The public dataset alias is `semianalysis_cc_traces_weka_062126`. Preparation
checks revision `23f152f6f0f9399a85901b89a6458def0ef16729`, verifies the full trace
file's SHA256, and loads all 393 traces. Revision checks before and after replay
reject a changed public corpus. The client has a separate virtual environment
and writable HF cache; it never writes into the model mount.

The command retains AgentX's scenario defaults: streaming chat, server token
counts, trace delays, subagent fan-out, first-turn prefix cache busting, and ten
warmup requests per lane. It does not shorten, truncate, or substitute the
corpus. Warmup and drain add time beyond the one-hour measurement window.
The served model name and local tokenizer path differ from a remote service;
tokenizer file hashes and the resolved client and server commands are saved.

`agentic-summary.json` preserves length and latency statistics, actual measured
duration, completed and failed requests, and total/per-GPU output throughput.
An early exit, cancellation or any failed request cannot pass the comparison
gate. The raw AgentX export remains authoritative for replay coverage, branch
statistics and warmup. Inspect the actual workload, cache traffic, weight/KV
precision and speculative acceptance before comparing throughput between
servers; matching a client command alone does not make these settings equal.
