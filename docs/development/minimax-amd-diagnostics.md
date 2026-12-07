# MiniMax AMD execution diagnostics

The manual MiniMax AMD validation workflow accepts `decoding=target` or
`decoding=dspark`. DSpark uses the pinned checkpoint's `dspark/` directory,
three draft tokens, and greedy target verification. The same serving harness
can exercise eager, decode-graph, and prefill-and-decode-graph execution.

This diagnostic branch profiles decode index work balancing with the same
long-history workload as the original scorer: TP4/C64, a 128K shared prefix,
1,024 new input tokens and 64 output tokens. Main KV uses FP8 E4M3 and index
keys remain BF16. Cache precision is unchanged by this candidate. The server
advertises a 256K context, uses 1,024-token prefill chunks and full graphs,
and disables Host cache for this device-resident comparison. Profile setup
and the server-command builder match the original diagnostic exactly.

Retain all rank/stage traces and reconcile scorer call counts, input shapes,
prefix hits and output token counts before comparing kernel times. Changes
in sums across ranks may include communication waits and are not serving TPS.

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


### Million-token and Host L2 validation

Kernel-IO validation first exercises explicit Triton byte-exact round trips,
mixed field packing, changed-copy graph replay and compilation reuse across
layers. Skipping either of the individual round-trip/packing/compilation suites
fails validation. NVIDIA layer-ready flag tests are excluded on AMD; the AMD
serving path uses events to signal completed layers.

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

The host-cache experiment accepts `host_cache_io=direct` or `kernel` for
`agentic_paths` and `agentic`. Direct IO copies DMA ranges. Kernel IO asks the
existing transfer layer to resolve mapped-host Triton access; unsupported mapped
access can resolve to DMA, so the requested CLI value alone is not proof of the
executed backend. `agentic_paths` also enables asynchronous cache event logging.
Preserve `[cache-event]` records from every rank, especially
`prefix_load_completed` and its `h2d_batch_timing`, and reject observation loss
before attributing latency to transfers. Both modes use the same event logging.
The throughput phase leaves that diagnostic logging off.

Compare transfer timings only after correct million-token retrieval and host
reuse pass. Copy-stream duration can include stalls between submissions; it is
not an isolated link-bandwidth measurement. On AMD, layer readiness uses events;
the mapped-host copy path does not enable NVIDIA-only device-ready flags.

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
At C64 the cache-pressure budget is 640 requests in addition to snapshot
primers. The stock 1,800-second warmup grace limits the drain after sending;
it is not a wall-clock cap on the entire count-based warmup. The client wrapper
has a separate 9,000-second deadline.

Every 30 seconds the wrapper prints new client log output and selected server
request/token counters, and appends a timestamped `agentic-progress.jsonl`
record. For AgentX, the enclosing GPU test runner inherits stdout so those
messages reach Actions directly. Detailed `agentic-client.log`, `server.log`
and JSON reports remain in the result artifact; there is no redundant outer
`smoke.log` for this phase. An unavailable metrics endpoint is recorded as a telemetry error, not
as zero throughput or a benchmark failure. These lifetime counters include
warmup and are diagnostic only; use the final profiling-window export for
throughput comparisons. The full client log is preserved, even when a verbose
interval exceeds the 16 KiB console-tail limit. Observations do not change
AgentX's warmup, request schedule, or measured window.

The wrapper also audits completed `profile_export.jsonl` request records each
interval. Any request error, cancellation or context overflow in either warmup
or profiling fails the run and invokes client/server cleanup. The client's live
`errors` counter can omit failures discovered later by its record processors;
it is insufficient as a pass gate. Partial JSONL writes wait for the next poll,
while an incomplete file at client exit fails validation. This stops a replay
as soon as its records establish that it cannot pass the zero-error comparison.

The served model name and local tokenizer path differ from a remote service;
tokenizer file hashes and the resolved client and server commands are saved.

The client needs both HF data caches and its own memory-mapped dataset cache.
`AIPERF_DATASET_MMAP_CACHE_DIR` and `AIPERF_DATASET_MMAP_BASE_PATH` point into
the writable client directory. The stock client's default uses the user's home
and does not follow `XDG_CACHE_HOME`. Preparation checks actual directory writes
and the stock cache lock before allocating the model GPUs; it saves
`agentic-cache-preflight.json`. A missing final report preserves the client exit
code and log tail instead of hiding the initialization failure.

`agentic-summary.json` preserves length and latency statistics, actual measured
duration, completed and failed requests, and total/per-GPU output throughput.
An early exit, cancellation or any failed request cannot pass the comparison
gate. The raw AgentX export remains authoritative for replay coverage, branch
statistics and warmup. Inspect the actual workload, cache traffic, weight/KV
precision and speculative acceptance before comparing throughput between
servers; matching a client command alone does not make these settings equal.


### FP8 KV with host-cache and AgentX validation

This experiment selects `--kv-cache-dtype fp8_e4m3` for the target model.
The MSA index-key cache and bundled block drafter retain BF16. The workflow
name includes `FP8 KV`; archived server commands identify the actual setting.
The model runtime, kernels and scheduler are unchanged from the FP8 serving
experiment. Writable AgentX client-cache preparation and explicit host-cache
IO selection are also available on this branch.

Validate million-token retrieval and evicted-prefix restoration with FP8 before
AgentX replay. Record the actual host-copy backend and memory footprint: main
K/V use one-byte elements, while BF16 index keys and draft K/V still consume
two bytes each. Kernel IO requires its byte-exact transfer checks; direct IO
provides a separate baseline. Do not infer equivalent cache capacity from total
host bytes when comparing against a different KV format.

Keep the public trace corpus, AgentX version, concurrency, measurement duration,
prefill budget and speculative settings fixed when comparing BF16 and FP8 runs.
Preserve the complete GSM8K result and distinguish numerical changes from
transport corruption or mismatched cache-write/read scales.


### Visible-context index partition with FP8 main KV

The CDNA4 decode indexer distributes visible key blocks across its fixed
64-chunk launch grid. A short request in a large context-capacity pool can use
all chunks rather than concentrating its work in the first few. Device-resident
sequence lengths control the partition; the launch geometry and buffer sizes
remain fixed for graph replay. NVIDIA retains capacity-based partitioning.
The score arithmetic and BF16 index-key storage are unchanged.

This branch combines that index partition with FP8 main K/V and the audited
host-cache/AgentX harness. Before model serving, the `paths` phase runs the
public MSA launcher reference checks, including four-token speculative
verification in an8192-block table and both BF16/FP8 main KV. Require TP4/TP8
serving, complete GSM8K and million-token host reuse before long-context replay.
Compare against the FP8 baseline with identical prefill budget, cache capacity,
real speculative verification and workload. Isolated index-kernel timing is
not evidence of an end-to-end serving speedup.
