# MiniMax AMD execution diagnostics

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

This control branch selects the existing `aiter_mxfp8` experts and FP8 main KV
storage, retaining BF16 index keys and the original prefill index kernel. It
uses the same full AITER source environment as the native-expert experiment,
so matching runs can separate dependency changes from expert-provider changes.
The native provider remains registered at reference priority and is not selected
by this server command. Full-model validation is required for the new dependency.

The pinned serving image lacks `aiter.ops.moe_nvfp4`. This branch therefore uses
a separate environment with full AITER source at
`22c18880b95c44a3bfdebdf4ab2dd9e7b15eb861`, including its pinned CK submodule and
ordinary package initialization. It retains the image's Torch/ROCm libraries
and records source/CSV hashes and submodule status in the run artifacts. Python
package metadata still describes the image wheel; `aiter.__file__` and the
source manifest identify the actual dependency override. The accepted serving
environment and sparse native-probe environment are separate directories.

Compare this control against the native branch with identical model, cache,
TP, graph, sampling and client settings. The selected expert provider is the
only server-command difference. Other AMD operator regressions run before model
startup. Runtime default dispatch and NVIDIA provider selection remain unchanged.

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

### Isolated native NVFP4 expert probe

On `minimax-amd-nvfp4-probe`, the existing `experts` phase tests the upstream
gfx950 native-NVFP4 implementation from
[AITER #7606](https://github.com/ROCm/aiter/pull/7606). It is pinned to AITER
`22c18880b95c44a3bfdebdf4ab2dd9e7b15eb861` and uses a separate environment and
compilation cache. Source imports use AITER's AOT import mode so this experiment
can call the required HIP op without importing unrelated expert backends.
The sparse checkout omits Composable Kernel; `ENABLE_CK=0` selects the bundled
header shim. The pinned builder's automatic `AITER_CK_FREE` define alone does
not select that shim and leaves compilation looking for `ck_tile/core.hpp`.
Preparation explicitly imports `aiter.ops.enum` to build/load the common tensor
binding skipped by AOT import mode. The native ctypes decode path does not need
that binding, but the Opus sorting path for large prefill batches does.
The working serving dependency is not replaced. No serving provider is added.

Preparation records the exact dependency revision and creates a probe-only
dispatch CSV selecting the existing deterministic stage-2 reduction kernels.
The stock BF16 table uses atomics; the FlyDSL force-reduce flag does not select
these HIP kernels. TP8's explicit 2048-row case uses the BF16-input variant of
its existing 1024-row stage-1 tile. Historical timing columns are removed from
the generated CSV because they do not describe the selected variants.

Ten arithmetic cases cover TP4/TP8 expert dimensions, small decode, 256-row
decode and 2048-row prefill, each at low and high activation magnitudes. They
use nonzero packed E2M1 weights, E4M3 block scales, distinct gate/up global
multipliers and externally supplied routes. An independent FP32 reference
includes the op's F16 input/intermediate rounding and MiniMax's alpha 1.702,
clamp 7 and beta 1. Each case replays a graph three times with changed inputs,
expert IDs and weights, including unnormalized routing weights.

A separate subprocess checks CPU-backed persistent allocations through three
release/resume cycles at each of four batch sizes, including large-batch sort
and workspace growth. It requires zero ordinary Torch allocator segments after
release, unchanged persistent addresses/data and unchanged resumed outputs.
These are dependency building-block checks; they do not establish full-model
accuracy, runtime integration or end-to-end performance. Credit the upstream
kernel authors when reporting them.


### Native NVFP4 padded-route adapter probe

The native AITER small-batch sorter assumes nonnegative expert IDs, and the
large-batch Opus sorter stores only one slot per token/expert pair. Mapping
several padded slots to expert zero loses routes and leaves reduction storage
unwritten. The isolated adapter under `thirdparty/aiter/nvfp4.py` assigns each
negative padded route a distinct unused ID with zero weight. A fused Triton
preparation kernel preserves valid IDs/weights and ignores NaN padding weights.
There are at least as many unused IDs in `[0, topk)` as masked slots, so matching
their cumulative counts supplies unique fillers without changing live routes.
Live IDs must already be distinct within each row. It also clears activations for fully
masked rows before expert evaluation: zero weight cannot suppress NaN computed
from an undefined graph filler row. Live input rows and valid route weights are
preserved without renormalization. It requires BF16 inputs and FP32/int32 route matrices.
No serving provider is registered or selected by this experiment.

The expert phase retains all eleven upstream arithmetic/lifecycle checks and
adds six adapter cases: TP4/TP8 decode and prefill with changing graph masks,
fully masked rows and batches with NaN activations and weights, empty input,
and repeated memory release/resume. Five preparation cases additionally exercise
every four/seven-route mask, strided input, row and column offsets above 2^31, and
reuse of the compiled kernel with a changed row count. There are 22 suites total.
The numerical reference ignores masked IDs independently. Release/resume grows
through 1, 17, 256 and 2,048 rows and requires zero ordinary allocator bytes,
restored persistent addresses/data and identical resumed output. The adapter
owns no persistent GPU tensors. AITER #7606 remains the source of the expert
kernels; this experiment covers TokenSpeed's routing boundary.

### Native NVFP4 registry and loader qualification

The provider branch retains all 22 raw/adapter checks and adds eleven public-API
cases, for 33 suites. Four cases select `aiter_nvfp4` through `moe_plan`, prepare
canonical weights with `moe_process_weights`, and execute with `moe_apply` at
TP4/TP8 decode/prefill geometries. They check unchanged automatic MXFP8 selection,
packed storage, preserved global scales, independent arithmetic, exact eager
versus graph output, changed masks and empty input. Six rejection cases cover
EP, activation parameters, layout and repeated live IDs.

A separate public-API lifecycle case grows through four batch sizes and three
release/resume cycles each. It requires restored parameter/input pointers and
data, identical resumed output, and zero ordinary allocator bytes after release.
This branch registers an explicit experimental provider; the workflow still
qualifies it in the isolated expert environment. It does not switch a model
server to native experts or establish full-model accuracy or throughput.
