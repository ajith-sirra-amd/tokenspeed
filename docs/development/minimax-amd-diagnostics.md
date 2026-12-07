# MiniMax AMD execution diagnostics

The `minimax-amd-index-storage-profile` diagnostic adds CPU scheduled-batch
annotations to Proton captures of the FP8 index-storage candidate. Model and
kernel code are unchanged from the index-storage dispatch checks. The profiler
retains the active stage's output name; capture validation rejects missing,
interleaved or incomplete windows and requires 12 forwards per rank and stage.
The runtime-profiler regression suite runs alongside all existing storage,
dispatch and lifecycle suites. Its environment preserves the assigned ROCR
device, removes the conflicting HIP selector and enables HSA tool registration.

Comparisons with the original BF16-index profile must explicitly identify the
index-storage precision change in the server command. Keep main-KV precision,
TP, prefill size, workload, image and software stack matched. Scheduled-batch
annotations do not establish equal device lengths, graph padding or launch
grids; summed GPU times are diagnostics rather than serving throughput.

The `minimax-amd-index-storage` experiment explicitly adds
`--msa-index-cache-dtype fp8_e4m3` to the existing FP8-main-KV server command.
It keeps the original index work assignment, PF1024, MXFP8 experts and DSpark
so index precision is the variable. Omitting the new option elsewhere retains
the model's index dtype. The operator casts match the separately validated
BF16/FP8 arithmetic and graph probe. The harness also runs real cache-plan and
pool tests, plus six memory release/resume cycles for each index dtype before
serving. Main K/V dtype and bytes must remain unchanged; FP8 index payload is
half the BF16 payload. Model accuracy, long-context retrieval and Host-cache
reuse require separate qualification. Do not infer a throughput gain or a
full-model FP8-index accuracy pass from the arithmetic probe.

The portable MSA registry declares independent BF16/FP8 main-KV and index
storage combinations. Public extend, decode and four-token verification tests
exercise selection, non-unit main-KV descales, cache-write rounding and graph
replays with changed queries and keys. Direct indexer arithmetic tests alone
do not validate this dispatch boundary. Queries and projected index keys stay
BF16, and both main-KV planes use the same storage dtype.

This diagnostic branch also preserves the retained profiler-test reports from
an earlier failed artifact upload during path-check setup. Source admission
and per-file SHA256 digests establish provenance; recovery does not rerun or
change those tests. New serving evidence remains separate from recovered logs.

The cache-plan fixtures initialize the real single-worker mapping before
building attention configuration, as serving does. The non-MSA rejection
fixture has a matching context limit so it reaches dtype validation. GPU
release/resume checks run in isolated memory-saver subprocesses.

GSM8K task files are pinned by revision and SHA256. Preparation reuses verified
original bytes from the runner environment cache before contacting the network;
the per-run dataset revision edit is applied only to the result copy. Temporary
DNS failures, connection errors, timeouts and selected retryable HTTP errors
get at most three download attempts. Permanent errors and checksum mismatches
fail immediately. This addresses observed task-download DNS failures before
inference; it never retries model evaluation or changes the scoring contract.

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

The `minimax-amd-long-prefill-profile` experiment changes only the profile
workload and its server context limit. It warms a 131,072-token shared prefix,
then submits 64 requests with 1,024 new input tokens each and 64 output tokens.
The existing Proton capture records 12 prefill and 12 decode forwards on every
TP rank. Main KV remains FP8; index keys remain BF16. The 655,360-token device
pool accommodates the shared prefix and suffixes without requiring Host IO.
This isolates long-history attention/index computation from cold-prefix loading
and Host transfers; it is not a replay throughput measurement. The ordinary
8K/1K benchmark workload remains unchanged.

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
