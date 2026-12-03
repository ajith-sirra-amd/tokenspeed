# MiniMax M3.1 on AMD: bring-up status

This branch prepares MiniMax-M3.1-Flash for TokenSpeed on AMD gfx950. Short
generation checks and TP8 throughput runs have passed on MI350X and MI355X.
TP4 validation and broader accuracy evaluation remain required. Use MI350X
for end-to-end model support and portability validation; use MI355X for performance,
profiling and optimization. Historical MI350X throughput runs are retained as
evidence, but further performance comparisons use MI355X. Results for one
parallelism size or execution mode do not validate the others.

## PR roadmap

### Phase 1: support with useful performance and passing accuracy

Deliver MiniMax serving on MI350X and MI355X, with TP4 and TP8 support,
explicit dependencies and reproducible server/client commands. MI355X TP4
is the primary performance configuration; retain TP8 portability checks.
Correctness on MI350X means end-to-end model support, including:

- Checkpoint loading/conversion, dependency setup and TP4/TP8 startup.
- Prefill, decode, sequential and concurrent generation, and completion/chat
  API behavior, including streaming, EOS and requested output limits.
- Batching and scheduling under supported concurrency/context limits, prefix
  caching, chunked prefill and graph execution for claimed configurations.
- Request completion and cancellation, repeated serving, resource cleanup,
  and memory release/resume for affected paths.
- Numerical kernel tests and model-level accuracy evaluation.

Validate each feature through this full path before claiming support.
DSpark is scoped to Phase 2; Phase 1 uses no speculative decoding.
Exercise load to validate functionality and stability
on MI350X; throughput sweeps and optimization profiles belong on MI355X.
MI355X also requires end-to-end support checks, in addition to performance.
Include checkpoint conversion, expert dispatch and model correctness tests,
graph replay and memory release/resume validation for the affected paths.

On MI355X, measure 8,192 input / 1,024 output tokens at C1/C8/C16/C32/C64, with a 70%
shared prefix and five-minute submission windows followed by drain. Report
actual cache reuse, completed and failed requests, total and per-GPU output
throughput, per-user decode speed, TTFT and TPOT. Performance must be useful
under concurrent load; reaching 70% of the SA reference is an initial target,
not a release requirement for a configuration without speculative decoding.

The 32-question GSM8K check is a bring-up gate, not sufficient evidence for
the support PR's accuracy claim. Before submission, run a pinned, broader
evaluation on the final supported configurations and compare with a trusted
baseline using the same questions, template and generation settings. Fix the
evaluation protocol and regression tolerance before inspecting the results.
Retain per-question outputs and validate the final changes on fresh servers.
Only claim support for configurations that pass their correctness checks.

This phase can use MXFP8 experts and BF16 KV without speculation. Native FP4
and compressed KV are follow-up work unless needed for useful baseline
performance. DSpark implementation and validation belong exclusively to Phase 2.
Keep machine-specific orchestration separate from the minimal
upstream support changes, tests and public recipes.

### Phase 2: match vLLM performance

Use MI355X TP4 as the primary comparison, with matching workload, concurrency,
prefix reuse, GPU count, generation settings and measurement windows. Pin both
stacks and disclose checkpoint and precision differences. Maintain a controlled
8K/1K comparison and add the heavier agentic workload after capacity and
correctness pass. Published SA agentic results remain a separate reference
until those workload settings are reproduced.

Profile prefill and decode, review the selected source paths, and close the
measured gaps with focused PRs. Enable and validate the existing DSpark support
in this phase for performance improvement and matching. Other candidates
include native FP4 experts and compressed attention/index KV; prioritize them
using measured evidence. Validate real speculative acceptance, end-to-end
support on both GPU types and accuracy. SA's synthetic
acceptance result must be labeled separately from real-acceptance results.
Match throughput within measured run variation under comparable latency and
accuracy constraints, using repeated measurements for the final claim.

### Phase 3: exceed vLLM performance

Start from the validated Phase 2 baseline. Capture actual GPU kernel timings,
map the leading prefill/decode costs to source, implement original kernel or
scheduling improvements, then recheck correctness and end-to-end performance.
Check open and closed PRs for duplication or necessary prerequisites; preserve
attribution when an existing dependency is needed. PR search is not the source
of the optimization plan.

Submit focused optimization PRs with numerical tests, reproducible profiles
and benchmarks, and a repeatable improvement beyond run variation on the
declared workload. Report latency, accuracy and memory tradeoffs alongside
throughput. Check MI355X TP4/TP8 for performance regressions and MI350X TP4/TP8
for correctness regressions. Do not infer a measured MI350X throughput number
from MI355X results.

## Development machine and model cache

- MI350X runner: `tokenspeed-mi350x-01`, custom label `mi350x`, model cache
  `/data/ajith/models`.
- MI355X runner: `tokenspeed-mi355x-01`, custom label `mi355x`, model mount
  `/share_nfs/models`. Verify the selected checkpoint before serving.
- The MI355X runner shares host `pit2-p03-g40` with the comparison runner
  `mi355x-amd_pit2_01` (label `cluster:mi355x-amds-2`). MI350X also has an
  InferenceMAX runner named `mi355x-amd_gbt350`, label `cluster:mi350x-amds`;
  despite its name, this host has MI350X GPUs. Schedule GPU work on each host
  sequentially and verify GPU release between jobs. CPU-only source review
  without device access may share a host with a GPU job. GitHub concurrency groups
  do not enforce exclusion across repositories.
- Report measurements with the actual GPU type; the two machines have separate
  workflow concurrency groups.
- Branch: `minimax-mi350x`.
- Initial checkpoint target: `MiniMaxAI/MiniMax-M3.1-Flash`, with MXFP8 dense
  projections and serialized NVFP4 routed experts.
- Checkpoint revision inspected on December 3, 2026:
  `ce7f4df87d2e05262f5775f373dac4772f134041` (public, ungated).

Set `HF_HUB_CACHE` to the selected runner's cache directory for downloads and
serving. When using Docker, bind this directory at the same container path and
pass the variable into the container. Pin the checkpoint revision when
preparing a download. The following example uses the MI350X cache.

After verifying sufficient space on the runner, the download command is:

```bash
export HF_HUB_CACHE=/data/ajith/models
hf download MiniMaxAI/MiniMax-M3.1-Flash \
    --revision ce7f4df87d2e05262f5775f373dac4772f134041 \
    --cache-dir "$HF_HUB_CACHE"
```

This is the preparation command, not evidence that weights have been
downloaded. The returned snapshot path is the model path for serving.

The `MiniMax TokenSpeed AMD bring-up` workflow has explicit phases:

- `inventory`: inspect host and cached-model metadata without allocating GPUs.
- `prepare`: download the pinned checkpoint in a CPU-only container while GPU
  tests validate existing MiniMax routing, MSA attention and MXFP8 building
  blocks from this checkout.
- `kernels`: repeat the GPU validation without downloading weights.
- `conversion`: validate NVFP4-to-MXFP8 conversion at MiniMax TP4/TP8 shapes,
  including separate gate/up scales and the intermediate BF16 rounding.
- `stack`: inspect PyTorch and package versions in existing vLLM images,
  without allocating GPUs, to select a compatible optional AITER environment.
- `experts`: test the experimental AITER expert adapter explicitly. It requires
  an image containing a compatible AITER/FlyDSL stack. The optional provider is
  registered through normal kernel discovery; select it explicitly with
  `--moe-backend aiter_mxfp8` during bring-up.
  The eight numerical cases are distributed across available GPUs and include
  MiniMax's full 128-expert bank. Artifacts retain the installed AITER API sources
  to distinguish adapter bugs from dependency-version differences.
- `runtime`: build and install TokenSpeed and its native engine from the
  dispatched source commit in the selected AITER image, check the CLI, then
  run MiniMax model-construction tests with an available GPU. It does not load
  the full checkpoint or serve requests.
- `smoke`: build the runtime, require all eight GPUs to be available, then run
  the expert and model-construction suites. Only if every suite passes, start
  a fresh target-only server at the selected `tp=4` or `tp=8` with BF16 cache, eager execution, 4K maximum
  context, 16K total cache tokens and eight sequence slots. Three short
  completion requests cover sequential and concurrent generation, followed by
  three chat requests using the checkpoint template and low reasoning effort.
  The chat gate requires short known answers (Paris, 2, Earth), and saves wrong
  responses before failing. Startup is
  limited to 15 minutes. Commands, server logs and responses are artifacts;
  successful smoke execution is not an accuracy or throughput benchmark.
- `benchmark`: run a target-only TP4 or TP8 fixed-length sweep with the stock
  `evalscope perf` executable, pinned to EvalScope 1.15.1 in an isolated client
  environment. Each prompt is exactly 8,192 token IDs: 5,734 shared prefix
  tokens plus 2,458 suffix tokens. `ignore_eos` and minimum/maximum output
  lengths require 1,024 output tokens. This synthetic workload measures
  throughput, not answer quality. A prefix-only, one-output-token warm-up
  precedes C1, C8, C16, C32 and C64. Each point submits for 300 seconds and
  then drains in-flight requests; reported throughput uses elapsed time
  including that drain. A 900-second request timeout and 1,250-second client
  bound prevent indefinite runs. The 4,096-request ceiling is a safety limit;
  reaching it before five minutes fails validation.
  Server limits are 10,240 tokens per sequence, 655,360 total cache tokens
  and 64 sequence slots, with GPU prefix caching enabled, Host L2 disabled,
  BF16 KV, the selected execution mode and no speculation. The larger cache can hold
  C64 even without sharing. The requested 70% prefix is a workload property;
  actual block-aligned reuse is measured from engine admission counters on
  port 8081, separately for each point, excluding warm-up. Hit counters appear
  only after that cache tier serves tokens, so absent hit series count as zero;
  the prompt counter must be present to verify that reporting is active.
  Artifacts include
  exact client/server commands, request data, metrics snapshots and incremental
  `benchmark-summary.json` / `.csv`. Input throughput includes cached tokens.
  Use `benchmark_concurrencies=1,8` for a shorter comparison; the default
  remains `1,8,16,32,64`. Every selected point still submits for five minutes.
  `execution_mode=eager` preserves the bring-up baseline. Explicitly select
  `execution_mode=decode_graph` to test decode replay at capture sizes
  1/2/4/8/16/32/64 while keeping prefill eager. Model precision, NaN checks,
  prefix workload and correctness gates stay the same. This mode is an
  experiment until GPU correctness and throughput validation passes.
  `execution_mode=full_graph` retains the same decode buckets and also enables
  a 512-token prefill graph bucket, matching the prefill chunk limit. This is
  a separate experiment: verify prefill capture/replay in the server log and
  pass the chat and kernel gates before comparing throughput or TTFT.
Run names include the GPU type, TP size, selected concurrencies and execution mode.
Select `tp=4` for the SA comparison; `tp=8` retains the portability baseline.
The host remains exclusively reserved and must pass the same eight-GPU idle
admission gate before kernel tests. The serving process uses only the selected
TP size; throughput per GPU divides by that size, and profiling requires exactly
that many rank traces for each stage. TP4 and TP8 require separate GPU validation.
The SA comparison is still affected by workload, cache, precision and speculation.
- `profile`: use the benchmark server limits and precision, repeat the chat
  correctness gate, require the gateway to acknowledge profiling on the single
  engine replica, then capture C64 with 8,192-token prompts and 5,734 shared
  prefix tokens. Warm the prefix and a 16-output-token batch first. The measured
  benchmark stays separate: profile requests generate only 32 tokens, long
  enough for 12 prefill and 12 decode forwards using `profile_by_stage`.
  The server enables ROCm tool registration with `HSA_TOOLS_DISABLE_REGISTER=0`.
  Require genuine GPU kernels from all selected TP ranks in both stages; missing
  ranks or CPU-only traces fail validation. Artifacts contain requests, traces,
  `kernel-summary.json`, combined `top-10-kernels.csv`, and separate
  `top-10-kernels-extend.csv` / `top-10-kernels-decode.csv`. Percentages use
  summed captured kernel durations, not benchmark wall time or workload shares.
- `accuracy`: repeat the smoke validation, then use the existing
  `test/single_request_benchmark/gsm8k_decode.py` chat client on the first 32
  GSM8K test questions. It runs greedy generation at concurrency four, with
  at most 3,072 output tokens and a bring-up floor of 28/32 correct answers
  (`--min-accuracy 0.875`). This small evaluation detects gross correctness
  regressions; it is not a full-dataset accuracy claim or a tuned performance
  baseline. Dataset setup happens before GPU admission, using a writable
  evaluation cache separate from the read-only model mount. The client command,
  log and per-question answer checks are retained, with a 30-minute client limit.

Select `runner_label=mi350x` for `tokenspeed-mi350x-01` with host model
cache `/data/ajith/models`, or `runner_label=mi355x` for
`tokenspeed-mi355x-01` with host mount `/share_nfs/models`. The optional
`model_cache` input selects a cache subdirectory when needed. Inventory lists
immediate entry names without following unrelated restricted symlinks, and
records discovered MiniMax checkpoints. Each GPU type has
its own concurrency group and artifact names, so the two machines can validate
in parallel. Server settings and the selected image are shared.

For an existing model directory, set `model_path` to its absolute path under
the mounted cache. On the MI355X runner, the discovered path is
`/share_nfs/models/MiniMaxAI/MiniMax-M3.1-Flash`. This path bypasses HF cache
layout assumptions and is mounted read-only for serving. Verification still
requires target and DSpark metadata and every indexed shard to be nonempty.
It records the configuration hash and weight sizes, and leaves the revision
unset because a flat directory does not establish a Hub revision. Its observed
configuration hash matches the pinned MI350X checkpoint; weight content hashes
have not been compared.

Dispatch `prepare` on branch `minimax-mi350x`. The image input selects the
container stack. If the reference is absent locally, setup pulls that exact
reference with a 20-minute limit; use a repository digest to pin the image.
Setup retains `image-setup.log`, including failures before any GPU work, and
records the base image's immutable ID and repository digests. It
uses separate Python environments inside containers and writes the
model cache as the runner UID. Source mounts are read-only. Only the GPU container
named for the current run is removed on completion or cancellation. A final
`always()` workflow step supplements the shell trap, since cancellation can
terminate the shell before its trap finishes. The
CPU-only downloader persists across GPU jobs under the revision-specific name
`ts-minimax-download-ce7f4df87d2e`, with a three-hour timeout. Its script and
completion report live in `.tokenspeed-minimax-<revision>` inside the cache.
Each GPU job records its state and recent download log. The kernel environment
and pip cache persist under the runner workspace, keyed by the immutable
image ID. Its site configuration explicitly inherits the image environment
containing ROCm PyTorch. A failed download is
resumed from cached blobs by the next `prepare` dispatch. GPU validation
success does not imply the download is complete; serving requires the
verified `checkpoint.json` report. To stop the download explicitly on the
runner, use `docker stop ts-minimax-download-ce7f4df87d2e`.
AITER, FlyDSL and Torch extension builds use writable directories in the same
image-specific environment cache; they do not require a writable image home.
`FLYDSL_RUNTIME_CACHE_DIR` explicitly overrides AITER's bundled cache, which is
read-only to the runner UID and cannot store kernels for new expert shapes.
The bring-up environment explicitly sets `AITER_FLYDSL_FORCE_REDUCE=1` to
validate route reduction without BF16 atomic accumulation. The atomic path
passed the independent reference threshold at all eight tested shapes/input
magnitudes, but failed the stricter repeated-execution comparisons during graph
replay and memory release/resume. Those tolerances remain unchanged.
Runtime installation uses a writable source archive named for the commit,
caches native builds in the image-specific environment, and constrains Torch,
AITER and FlyDSL to the image's installed versions. A CLI/import pass does not
establish generation correctness. Runtime setup has a 50-minute build limit.
It builds a cached container layer with the OpenSSL and OpenMPI development
packages required by TokenSpeed's ROCm CI. The layer records its immutable GPU
base image and reuses that base's Python/compiler caches; inference containers
still run as the runner UID. Both base and resulting image IDs are recorded.

GPU suites run concurrently on gfx950 devices with less than 2 GiB already
allocated; GPUs with larger existing allocations are left alone. The phase
waits up to 15 minutes for availability, polling allocations every 120 seconds
when all devices are occupied. The wait retains the same 2 GiB admission limit;
it never stops another workload. Availability snapshots are saved in artifacts.
Each suite must execute at least one passing test, and any failing suite fails
the phase.
The runner logs a heartbeat every 120 seconds during download and validation.
Dependency setup and GPU validation appear as separate workflow steps. Package
installation has a 20-minute limit; each GPU suite has a 30-minute limit.
Validation heartbeats include individual suite progress and GPU utilization.
Expert phases also validate conversion in the selected image. Conversion
release/resume tests cover both first use and warmed kernels and record loaded
HIP library paths to diagnose preload/toolchain mismatches.
The bring-up environment builds `torch_memory_saver==0.0.10` from source with
`TMS_PLATFORM=hip`: the PyPI wheels target CUDA, and the previous 0.0.9.post1
Python loader does not resolve ROCm libraries. This dependency change remains
dependent on a HIP source build; the ROCm requirement is pinned to 0.0.10.
Artifacts include package versions, GPU inventory, individual test logs and
JUnit reports. Checkpoint verification checks configuration and indexed shard
presence and size; it does not hash weight contents. These checks are building
block validation, not full-model inference or throughput results.
Inventory includes GPU process IDs and container process names to identify
existing allocations. It omits process arguments and container environments.

## Integration boundary

The existing TokenSpeed MiniMax model and DSpark implementation remain the
starting point. Runtime code dispatches kernels through `tokenspeed-kernel`.
Vendor libraries and adapted kernels belong behind that package boundary.

The vLLM reference inspected for this work is commit
`8a36f080e2a28a91137d86ef503eab6e37d0a9d4`:

- `vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py`
  dequantizes expert weights in bounded chunks, preserving the checkpoint's
  global-scale convention and the distinct gate/up scales.
- `vllm/model_executor/layers/quantization/online/mxfp8.py` requantizes those
  chunks to MXFP8.
- `vllm/model_executor/layers/fused_moe/experts/aiter_mxfp8_moe.py` executes
  MXFP8 experts through AITER, including MiniMax's generalized SwiGLU.
- `vllm/models/minimax_m3/amd/` contains AMD sparse attention, index scoring,
  NVFP4 cache writes and their host wrappers.

TokenSpeed already provides gfx950 MXFP8 dense GEMMs and portable MiniMax MSA
prefill/decode. The experimental provider converts NVFP4 checkpoint experts to
MXFP8 with group32 scales and uses AITER for execution. Hardware admission for
`mxfp8_nvfp4` accepts gfx950 through that provider and retains capability 100
for native NVIDIA execution. Other AMD architectures are rejected. This is
bring-up enablement; it does not establish full-model inference correctness.

## Validation sequence

1. Inventory the actual runner, available ROCm image and cached model revision.
2. Implement and test expert weight conversion and AMD MoE dispatch. Check
   distinct gate/up global scales, routing weights, clamping and SwiGLU
   semantics against the working vLLM path.
3. Validate a short target-only prefill/decode using an explicitly documented
   cache format. This first correctness configuration is not a performance
   comparison with the optimized vLLM NVFP4-cache configuration.
4. Complete Phase 1 correctness and accuracy validation on each claimed
   GPU/TP configuration, and fixed-length performance validation on MI355X,
   before preparing the support PR.
5. For Phase 2, investigate NVFP4 attention and index-cache kernels within TokenSpeed's cache
   allocation, page tables and graph execution. Validate batching, prefix
   reuse, request retraction and memory release/resume.
6. Enable DSpark and validate target verification and accepted-token handling.
7. Compare with vLLM using the same checkpoint, precision, client workload and
   GPU count, prioritizing MI355X TP4. Profile the correct baseline before proposing new kernel
   optimizations; check existing PRs for duplication and preserve attribution
   for any reused code.

Only validated configurations should be promoted into the main model recipes
or described as supported. A working MI350X result does not establish MI355X
throughput.

## Verified preparation on December 3, 2026

Run `47049260727` downloaded the pinned checkpoint into
`/data/ajith/models/models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/ce7f4df87d2e05262f5775f373dac4772f134041`.
The target and DSpark indices reference 49 present, nonempty shards totaling
252,418,287,306 bytes. The first GPU validation attempt failed because a nested
Python environment did not inherit the image's ROCm PyTorch environment; the
follow-up explicitly inherits those package paths and caches its dependencies.
No inference or throughput result is established by this preparation.

Run `47050930839` executed 94 passing tests across routing, MSA BF16/FP8,
MXFP8 GEMMs and FP8 block quantization. The phase failed because the separate
MXFP8 quantization selection only contained a skipped NVIDIA test; that lane
now selects the gfx950 quantizer test and is repeated with the expert tests.
Run `47051015899` passed 14 conversion tests, including exact comparisons at
MiniMax TP4/TP8 shapes and output addressing beyond 2 GiB. Its release/resume
test stopped at the CUDA-only memory-saver dependency, before exercising the
allocation lifecycle. Full conversion validation still requires that rerun.

Run `47055348033` passed all 16 conversion tests in image
`vllm/vllm-openai-rocm:nightly-rocm100-9c1d45c21836370104d4eb51d3b46eda20719c47`
(local image ID prefix `13466c7b5ac8`, Torch 2.13.0+rocm10.0.0). This includes
three release/resume cycles with first-use and warmed kernels. The earlier
ROCm 7.2.4 runner image loads both system and Torch-bundled HIP libraries under
the preload hook and fails Triton module loading; it is not a validated
memory-saver deployment.

The same validated Linux amd64 image can be selected immutably as
`vllm/vllm-openai-rocm@sha256:dcc099d8f37cbc3bbf504b88122592e82f86999789e8fb06204601faea6de487`.
Its registry config digest matches the previously tested local image ID.

Run `47062011388` passed all 31 expert-phase GPU tests in the selected ROCm 10
image, plus two CPU admission checks. The GPU checks cover all eight numerical
cases and graph replay, repeated weight release/resume, unsupported-semantics
rejection, activation quantization and weight conversion. This run uses writable
AITER/FlyDSL caches and `AITER_FLYDSL_FORCE_REDUCE=1`. No comparison tolerance
was relaxed. Full-model generation remains a separate validation gate.

Run `47062863414` repeated the 31 expert checks and passed 14 model-construction
and hardware-admission tests. TP8 server startup then exposed an indexer guard
that rejected four index heads across eight ranks, although the fused projection
already replicates index-query heads with KV heads. The indexer's local head
geometry now follows that replication. Tests compare TP1/2/4/8 norm/RoPE outputs
with the unsharded indexer and check projection sharding across those replicas.
The GPU indexer test keeps the RoPE table in FP32 while casting only its norm
weights to BF16, matching the attention-prologue precision contract.

Run `47065349250` passed 60 expert, model and projection checks, including the
TP8 indexer comparisons. The full server loaded its weights but then rejected
the launcher's obsolete `triton_attn` name. The launcher now uses `triton` for
the dense sub-backend, with registry validation at GPU-phase entry and before
server launch. This check needs a visible GPU because TokenSpeed's registry
detects the platform when imported; the CPU-only setup phase cannot import it.
The GPU driver runs as a module from the checkout root so its shared bring-up
helpers resolve through the same package path as the smoke client.
Sparse layers continue through MSA. Generation is still pending.
Run `47069559097` repeated all 60 checks but exposed a dense-leaf construction
error: the MSA wrapper passed its sparse component to the MHA backend, which
requires MHA-specific options. The wrapper now constructs an MHA compute
configuration for dense leaves, preserving the shared MSA cache and forwarding
the dense softmax threshold. Regression coverage binds the real dense and
sparse leaves to an MSA pool, including default and explicit Triton selection.
Run `47071934561` passed all 64 checks and completed raw generation on TP8.
The raw responses were garbled, so this establishes server execution only.
The follow-up chat gate distinguishes untemplated completion behavior from
incorrect inference before spending time on the GSM8K evaluation. Model
correctness and throughput remain unvalidated.
Triton compilation caches now persist with the image-specific environment,
including separate GPU-test lanes, to avoid recompiling unchanged kernels on
every retry.

The experimental AITER adapter retains explicit shuffle metadata, converts the
checkpoint's independent gate/up scales, uses MXFP8 dynamic activation
quantization, and validates generalized SwiGLU alpha 1.702 / beta 1.0. Initial
scope is EP=1 with tensor parallelism owned by TokenSpeed. It rejects deferred
finalization and PDL. Runtime tests verify that MiniMax model construction
selects this provider and preserves the checkpoint's global-scale convention.

Reports persist under `$RUNNER_WORKSPACE/.minimax-results/<run-id>` on each
host, including raw profile traces. Artifact uploads are best effort because
the account can exhaust its Actions storage quota. Compact JSON reports also
appear as `MINIMAX_REPORT` records in job logs; an upload failure does not
turn a passed GPU test into a failed test, and never overrides a failed
correctness or profiling step. Inventory-only runs may be archived locally
and deleted from Actions after their measurements have been consumed.

The `profiler_probe` phase reserves the host but runs only small matrix
operations on GPU 0, without model weights. It compares ordinary profiling
with `profile_all_threads=True`, starting/stopping on the main or forward
thread, and warming up Kineto on the main thread before worker capture.
Each case runs in a fresh process, with and without stack recording. A
JSON-containing forward annotation also checks Chrome-export escaping;
invalid traces are retained and reported alongside independent event-API
GPU counts. Probe success means the experiments completed, not that every
variant captured GPU events. It records profiler library paths,
and supported activities so a broken collector is diagnosed before another
full model profile. It refuses any GPU with 2 GiB already allocated.
The probe reuses the prepared TokenSpeed Python environment. After verifying
imports separately, the current matrix runs Torch GEMMs with and without a
TokenSpeed Triton launch, comparing main-thread profiler initialization before
worker capture. Shape recording is enabled, and supported-activity discovery
runs after capture so it cannot change initialization. The tiny Triton add is
checked numerically before capture. The report includes loaded HIP libraries.

The profile summarizer preserves original traces. If this ROCm image exports
unescaped JSON inside a `tokenspeed.forward.v1` annotation, it validates the
embedded metadata and writes a repaired copy under `traces/repaired/`.
Reports list repair counts. Unrelated corruption and captures without actual
GPU kernels still fail validation.

The native-thread probe tests a C++ thread that attaches and
releases Python separately for start, GPU work, and stop callbacks, matching
the Rust host's interpreter lifecycle. Ordinary and all-thread captures,
with and without main-thread initialization, recorded kernels. The current
matrix checks another startup difference: importing the native host before
Torch, as serving does, with and without main-thread initialization. It enables
Kineto diagnostics using `KINETO_LOG_LEVEL=0`, in fresh processes.

`minimax_amd_attach_probe.py` separately checks ROCprofiler attachment to its
own tiny Torch/Triton child. The child starts with `ROCP_TOOL_ATTACH=1` before
HIP initialization. This collector remains experimental: the installed image
did not create its attachment thread, so it is not used for full profiles.
