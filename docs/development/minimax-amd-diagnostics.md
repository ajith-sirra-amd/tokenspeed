# MiniMax AMD execution diagnostics

## Host waiting and dense projection review

The serving control is `4fd3c342f481047784d69d50a9f56ca1897e8625`.
The decode profile assigns 47.27% of summed kernel duration to the fused
Iris collective and 13.55% to dense MXFP8. Collective duration includes
waiting: most calls are short, with millisecond outliers near forward
boundaries. It is not a directly recoverable fraction of serving time.

The host trace contains repeated millisecond `aten::copy_` spans, including
the `[3,32]` row-slot upload from `InputBuffers._stage_row_slots`. That
upload already uses a fresh pinned allocation and `non_blocking=True`.
MSA target metadata copies sequence lengths and page tables into persistent
device buffers; the block drafter broadcasts its table into seven positions.
Caching must preserve page changes, admission ownership, retraction and
overlapped-forward lifetimes. A previous isolated MSA copy/reset fusion did
not qualify for serving. Exact API/stack attribution under four-rank load is
still needed before changing transfer or collective semantics.

C16 with seven proposals verifies 128 target rows. The three large MiniMax
projections had no native UE8M0 M128 overrides. Two earlier rotating-weight
MI355X probes agreed on lower-latency configurations, deferred from serving:
QKV/index 31.65 to 25.48 us, attention output 20.63 to 18.46 us, shared
gate/up 19.91 to 16.78 us. This experiment installs those three settings;
shared-down's roughly 1.5% difference is left alone. The first and third
keep their original CTA counts, so grid underfill alone does not explain
the gains: wave layout and pipeline depth also change. The BF16 MFMA on
exactly upcast E4M3 values, FP32 accumulation, scale contract and checkpoint
layout are unchanged. This does not implement the preshuffled-weight design
in open upstream PR #4688.

`gemm_tune` first validates the full decode suite, including M65/M128
boundaries, cancellation, graph replay, compile reuse and memory
release/resume. It then compares the parent M128 heuristic with the selected
configuration and other existing tiles in alternating timing order, five
rounds and at least 512 MiB of rotating weights. M64 is an unchanged control.
A kernel win requires an unprofiled serving comparison before any throughput
claim. These experiments remain separate from public PR branches.

## M128 serving qualification

The fork-only `benchmark` phase on this branch runs baseline/candidate/baseline
in one TP4 server with no active profiler. It restores the three parent M128
heuristics, applies the candidate table, then restores the heuristics again.
Each phase reloads the tracked Gluon registry module and recaptures graphs;
the AMD implementation package itself is outside the runtime source tracker.
Every rank logs its actual selected configurations. The source is restored
in `finally`, and the enclosing harness stops the server on success or failure.

Five fully warmed 132096-input/1024-output waves per C4/C8/C16 phase retain
all individual timings, token counts and prefix metrics. C4/C8 are controls
because the changed bucket covers 65–128 target rows. Host NUMA placement is
recorded outside timed waves. A serving gain must exceed baseline drift and
must reproduce before another AgentX comparison. Synthetic acceptance does
not establish accuracy; this is a controlled throughput qualification.

## Native Gluon index serving candidate

`minimax-mi355x-gluon-index-serving` enables the qualified scorer only for
gfx950 BF16 queries with NVFP4 index keys. The existing MSA facade retains
cache writes, score buffers, masks and top-k selection. Other formats and
platforms retain their existing path. Before model startup, the workflow
runs the 14 new GPU checks plus the existing packed-index/selection suite.

Probe run `49515520209` passed all 14 checks. With 128K history, C16 and
query width eight, five alternating graph timing rounds measured 142.04 us
for the portable scorer and 67.56 us for Gluon with 256 splits: 52.4% less
kernel time. All measured 8K/128K cases improved; this is not serving TPS.
The serving branch removes the two HIP queue controls, restoring the launch
environment of the completed AgentX baseline. Client requests, model/cache
formats, DSpark seven proposals and synthetic acceptance 4.04 are unchanged.

## Native NVFP4 index conversion experiment

`minimax-mi355x-gluon-index-score` adds an isolated Gluon scorer for the
20% decode hotspot in the fresh C16 trace. It replaces software E2M1
unpacking with gfx950 native conversion and gives MFMA explicit layouts.
The cache format, BF16 rounding and causal/forced-block rules are preserved.
Serving dispatch is unchanged until the GPU tests and rotating-cache
comparison pass. The `index_check` phase uses one otherwise idle GPU and
does not load the model. It is separate from the HIP-queue serving candidate.

## HIP queue control experiment

`minimax-mi355x-sa-hip-queues` differs from the SA C16 profile by explicitly
setting `DEBUG_HIP_DYNAMIC_QUEUES=0` and `DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`
for the AMD validation container, including its kernel tests and serving
processes. These are the live SA recipe's HIP queue controls. The pinned base
image does not define either variable. Model weights, kernels, client requests,
cache formats and synthetic acceptance are unchanged.

The control profile is run `49508482025`. Its four C16 decode forwards on
every TP rank are valid, but its prefill purity gate failed. The next capture
keeps identical requests and labels that first window `PREFILL_WAVE`: its
kernels include both prefill and any overlapped decode, and must not be
reported as pure prefill. Compare forward metadata, per-rank
device timings, host copy/dispatch spans and request durations before choosing
the next AgentX candidate. The old profile's fused collective median was about
11–12 microseconds, but a few calls at forward boundaries waited about 20 ms;
this is a hypothesis about scheduling overhead, not a measured optimization.
The environment is recorded in validation and serving-process inventories.

## SA C16 profile

The `minimax-mi355x-sa-profile` experiment profiles the server settings from
AgentX run `49489428723`: TP4, C16, PF32768, 32 sequence slots, memory fraction
0.85, automatic KV sizing, million-token context, prefill graph cap 2048 and
DSpark seven proposals with synthetic acceptance 4.04. Main KV stays FP8,
index KV stays NVFP4 and target experts use native Gluon W4A4. This diagnostic
uses a 128K shared prefix and 1K new tokens; it is not an AgentX throughput
measurement.

The earlier step-limited prefill capture contained a decode forward because
the overlapping executor launched it before the first forward's commit stopped
the profiler. Requesting one output token still allows a speculative decode
to launch before completion is observed. Keep that capture as `PREFILL_WAVE`,
with all actual forward modes recorded, and explicitly stop after it drains.
A separate 1024-output-token streaming wave starts decode capture after all
C16 requests emit text. This decode window must contain only decode forwards
at C16; every TP rank must contain real GPU kernel events. The first window
is a mixed workload diagnostic, not a pure-prefill top-ten ranking.
Raw captures and batch annotations remain available even if this gate fails.
The two-minute GPU observations also record power, clocks and temperature,
so high activity can be checked alongside possible clock or power limits.

Archived SA C16 and current TS have almost equal uncached input per completed
request (about 4075 and 4094 tokens). Their cache-hit percentages differ because
the replay completes a different prompt mix. Current TS admission queues are
nearly empty and active KV occupancy peaks below 41%. Compare execution costs
before changing cache capacity or sequence limits. Summed collective kernel
durations can include rank waiting; they are not independent wall-time savings.

## M64 serving experiment

The `minimax-mi355x-gemm64-serving` branch adds four measured UE8M0 projection
tile settings for the 64-row decode bucket. The isolated probe covers all four
MiniMax TP4 shapes with an FP32 reference, changed-input graph replay, split-K
counter checks and at least 512 MiB of rotating weights. It also measured M128;
those settings are deferred so this serving comparison isolates the M64 change.

Before `benchmark` and `accuracy`, the workflow runs the full decode-GEMM
regression suite, including the M33/M64 bucket boundaries, repeated graph replay,
and memory release/resume after scratch growth. The fixed 8K/1K C32/C64 workload
and parent settings are unchanged. Kernel timings alone do not establish a
serving throughput improvement.

The `minimax-amd-decode-benchmark` branch measures those combined decode
changes with the existing fixed 8K/1K client at TP4, C8/C64 and a 70% shared
prefix. It first recovers the completed baseline run `48003523018`, whose
artifact upload failed, using source-revision checks and per-file SHA256
verification. Recovery uses no GPU work. The runtime, kernels, client and
server settings are unchanged from the combined candidate; the comparison
uses the same pinned image as the baseline. Audit the recovered baseline's
commands and results before drawing a throughput conclusion. This fork-only
experiment does not dispatch agentic workloads or modify the support PRs.

The `minimax-amd-decode-combined` experiment combines the selected gfx950
MXFP8 decode GEMM tiles with visible-block partitioning in the MSA decode
scorer. Both production kernels and their direct regression tests are copied
unchanged from the independently qualified candidates. The scorer uses the
device-resident visible sequence length to distribute work across a fixed grid
on CDNA4; other platforms retain capacity-based partitioning. The GEMM change
is confined to gfx950. Main K/V stays FP8, index keys stay BF16, and the original
prefill scorer, DSpark, PF1024 and full graphs remain selected. Combining the
changes requires fresh TP4/TP8 serving, full GSM8K, retrieval and Host-reuse
validation. Individual timing gains do not establish a combined TPS gain.

The serving phase explicitly runs both the MSA launch/graph tests and the
complete decode-GEMM suite before loading the model. Profiles use the same
CPU+Proton capture as the original and individual candidates, keeping scheduled
batch evidence separate from GPU time. The accuracy harness also reuses
checksum-verified original task assets and bounds temporary network retries;
its dataset, prompt, scoring and generation settings are unchanged.

The combined branch also retains the qualified AgentX harness's 30-second
client/server observations and incremental raw-request checks. Warmup failures,
context overflows and cancellations stop the run without producing an accepted
throughput result. The stock client, dataset, concurrency, warmup behavior and
measurement duration are unchanged. These checks make long replay progress
visible; they do not make cold prefill faster.

The manual MiniMax AMD validation workflow accepts `decoding=target` or
`decoding=dspark`. DSpark uses the pinned checkpoint's `dspark/` directory,
three draft tokens, and greedy target verification. The same serving harness
can exercise eager, decode-graph, and prefill-and-decode-graph execution.

This branch qualifies the selected AMD dense MXFP8 decode tiles with FP8 main
KV and BF16 index storage. Its kernel and regression-test files are identical
to the implementation that passed 68 GPU checks, including graph replay,
selection boundaries and repeated memory release/resume. Model-level checks
use the accepted FP8 serving configuration with the original prefill and decode
index kernels. Expert execution remains on the image's existing MXFP8 provider.

Qualify TP4 and TP8 serving, then full GSM8K before claiming model-level
improvement. The profile phase uses the original long-history diagnostic:
128K shared prefix plus 1,024 new tokens, C64, 64 output tokens, full graphs and
Host cache disabled. Raw rank/stage traces must match the parent workload and
reconcile with reported kernel times. Isolated tile timings and summed GPU
durations do not establish serving throughput.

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

The `minimax-amd-profile-metadata` diagnostic enables CPU capture alongside
Proton using the existing runtime profiler. `forward-summary.json` retains the
scheduled request count, input and prompt lengths, and prefill prefix lengths
for each forward on every rank. Missing stage/rank annotations fail the
diagnostic. GPU durations come exclusively from Proton kernel events; CPU
spans are never counted as GPU work. Existing malformed Kineto annotation
strings are repaired only in separate copies, preserving original evidence.
These annotations do not include graph padding, current device sequence
lengths or kernel launch grids. Equal scheduled batches alone therefore do
not establish identical device shapes. CPU instrumentation adds overhead, so
any timing comparison requires both branches to use the same instrumentation;
the older Proton-only measurements remain a separate series.

The earlier stage-based FP4-index capture could include overlapping decode.
The SA C16 profile above replaces it with separately controlled workload waves.
`profile-workload.json` records the requested capture and `forward-summary.json`
records actual batches. These diagnostics do not replace unprofiled throughput.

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
The bundled block drafter retains BF16. Archived server commands and cache
diagnostics identify the actual target and index-key storage formats.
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

### DSpark qualification after decode tuning

The workflow title identifies the model, AMD device, TP size, decoding method
and validation workload. Select `decoding=dspark` to exercise the checkpoint's
bundled drafter with three draft steps, four verification tokens and real greedy
acceptance. The M64 decode-GEMM settings remain the same as the target-only
experiment; changing the decoding input does not apply another kernel patch.

Run serving path checks before full GSM8K. These cover prefix reuse, streaming,
mixed-length batches, context-limit rejection, cancellation and graph replay.
The decode-GEMM regression suite runs before serving. Retain the raw DSpark
metrics and independently check that draft/verify work occurred and that the
saved acceptance counts agree with the counters. Do not enable synthetic
acceptance for accuracy. Measure throughput only after these checks pass;
fixed-length results remain separate from agentic replay.

## Native Quark MXFP4 serving experiment

Select `moe_backend=gluon` and the Quark MXFP4 model directory for native FP4
experts. The MXFP8 checkpoint continues to use `moe_backend=aiter_mxfp8`.
DSpark explicitly keeps its own MXFP8 backend. Both use the existing server
harness and graph settings. Kernel registry selection logs are enabled so that
actual expert selection can be checked in the saved server log.

Checkpoint verification includes single-file DSpark weights; a draft config
alone is insufficient. Start with a TP4 smoke run with real acceptance before
full GSM8K and matched 8K/1K throughput. A successful smoke run verifies a few
responses, not full model accuracy or a throughput improvement.

### Native FP4 larger-prefill qualification

The experimental validation workflow admits 4,096- and 8,192-token prefill
chunks in addition to the existing sizes. Full-graph execution captures the
same chosen size; the target and draft models, precision, TP size and client
workload remain unchanged. The generalized MiniMax FP4 expert reference and
changed-input graph checks include both larger row counts.

Use real-acceptance long-context retrieval and repeated-prefix checks before
benchmarking a larger chunk. The saved per-request elapsed times include
output generation, so they are correctness diagnostics rather than pure
prefill throughput. A chunk-size throughput comparison must use the same
fixed client workload on both sides. A larger chunk may improve prefill
batching while delaying concurrent decode; passing correctness does not
establish a serving improvement.


### Live SA C16 scheduling comparison

The experimental workflow accepts `server_settings=sa_c16`, with `phase=agentic`,
TP4, C16, `prefill_chunk_size=32768`, `execution_mode=full_graph`,
`decoding=dspark_sa`, `index_cache_dtype=nvfp4`, and `moe_backend=gluon`.
It uses the native Quark MXFP4 checkpoint. `server_settings=previous` retains
previous experiments for controlled comparisons.

Reference: [SA MI355X recipe at 173d66c75c](https://github.com/SemiAnalysisAI/InferenceX/blob/173d66c75cd4e1dadd3546a05d4dc2f90591538d/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/vllm/mi355x-fp4/agentic.yaml).
The [golden acceptance table](https://github.com/SemiAnalysisAI/InferenceX/blob/173d66c75cd4e1dadd3546a05d4dc2f90591538d/inferencex-e2e/infx/golden_al_distribution/minimax-m3.1-flash__dspark__native__probabilistic-block.yaml)
assigns 4.04 to seven draft tokens. The older 2.88 value belongs to three.

| Control | SA C16 | This TokenSpeed experiment |
|---|---|---|
| Parallelism / client concurrency | TP4 / C16 | TP4 / C16 |
| Per-iteration token budget | 32768 | `--chunked-prefill-size 32768 --max-prefill-tokens 32768` |
| Maximum sequences | 32 | 32 |
| GPU memory fraction | 0.85 | 0.85; automatic token-pool sizing |
| Context limit | 1048576 | 1048576 |
| GPU prefix cache / host offload | Enabled / none | Enabled / `--disable-kvstore` |
| Prefill graph limit | 2048 tokens | 2048 tokens, independent of the 32768 scheduler budget |
| Draft proposals / acceptance | 7 / synthetic 4.04 for throughput | 7 steps, 8 verification tokens including bonus / synthetic 4.04 |
| Target expert math | Native W4A4, AITER | Native W4A4, in-tree Gluon |
| Main KV / index cache | NVFP4 / NVFP4 | FP8 / NVFP4 |
| Draft KV | FP8 | BF16 (current TS block-drafter contract) |
| Dual-batch overlap | vLLM DBO | No equivalent switch enabled |

The decode graph-size flag in TS counts sequences: 32 sequences times eight
verification tokens is 256 tokens. It is not interchangeable with vLLM's
token-based graph flag. The preset leaves shared-expert dispatch, index-history
parallelism, sampling distribution and rendering on TS's existing paths; those
are not established equivalents of SA's implementation switches. This matches
available scheduling controls, not every vLLM execution feature.

The same AgentX client, pinned corpus and one-hour measurement are retained.
Kernel reference checks now include 32768 input rows before serving. Startup and
short generation checks precede replay; synthetic output is never an accuracy
result. Saved server commands and metrics are the evidence of active settings;
do not call the preset validated until its GPU run succeeds.

The `benchmark` phase accepts the same `sa_c16` scheduler settings as AgentX
and profiling: a 32768-token prefill budget, a separate 2048-token prefill
graph limit, and 32 sequence slots. The workload changes without changing
the server configuration; accuracy phases still reject synthetic acceptance.

Serving A/B/A edits a writable archived copy of its selected Python module.
The container mounts this single file over its usual import path, so reload
sees the edits while the runner checkout remains read-only. The helper
restores the archived module before the experimental server exits.
