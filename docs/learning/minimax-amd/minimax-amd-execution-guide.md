# Understanding MiniMax execution on AMD with TokenSpeed

This guide connects the inference concepts to our MiniMax-M3.1-Flash work.
Read it alongside the [end-to-end vLLM versus TS comparison](minimax-vllm-vs-tokenspeed.md)
and the [validation and reproduction guide](minimax-amd-bringup.md).
The result tables are a snapshot of completed experiments, not a live dashboard.
For revision scope and reproduction, see the
[validation record](minimax-amd-bringup.md#source-revisions).

## Navigation

There are three maintained learning documents for this work, in reading order:

- **Study:** this guide explains concepts, evidence and source paths.
- **Compare:** the [vLLM versus TS audit](minimax-vllm-vs-tokenspeed.md)
  follows the entire MiniMax request path, identifies optimization candidates,
  and explains MI355X applicability and NVIDIA isolation of the support PRs.
- **Operate:** the [bring-up recipe](minimax-amd-bringup.md) records source revisions,
  reproduction settings and validation evidence.

Read in order, or jump directly to a topic:

1. [Model and hardware scope](#1-model-and-hardware-scope)
2. [One request through the engine](#2-follow-one-request-through-the-engine)
3. [Speed of Light and hardware limits](#3-what-speed-of-light-means)
4. [Enabled and missing TS paths](#4-which-ts-paths-are-engaged-in-our-minimax-integration)
5. [MI355X results and metric meanings](#5-our-measured-mi355x-results)
6. [Comparing SA and TS](#6-why-the-sa-comparison-needs-care)
7. [Server settings and executables](#7-the-server-settings-that-choose-our-paths)
8. [End-to-end correctness](#8-correctness-means-the-whole-model-lifecycle)
9. [An optimization investigation](#9-how-to-investigate-an-optimization)
10. [Source-code reading order](#10-a-practical-source-reading-order)
11. [Exercises](#11-exercises-using-our-results)

## 1. Model and hardware scope

This study covers MiniMax-M3.1-Flash inference on AMD gfx950, which includes
MI350X and MI355X, with tensor parallelism of four or eight GPUs. Correctness
and performance are separate questions: a path can produce correct answers
without using the fastest implementation for its workload.

The recorded MI350X runs establish end-to-end support and execution-path
behavior. The performance tables use MI355X. A kernel timing on one GPU type
does not establish the timing on the other, even when both share gfx950.

Use a complete checkpoint snapshot when reproducing a run. If weights are
stored in a Hugging Face cache, preserve the snapshot's symlinks to its blobs.
Always record the checkpoint revision, software versions, GPU count and actual
server configuration with the result.

## 2. Follow one request through the engine

```mermaid
flowchart TD
    A[Client request] --> B[Gateway and tokenization]
    B --> C[Native control loop and C++ scheduler]
    C --> D[Find reusable prefix and admit request]
    D --> E[Prefill uncached prompt tokens]
    E --> F[Decode subsequent output tokens]
    F --> G{Finished?}
    G -->|No| F
    G -->|Yes| H[Return final response and release request resources]
    C -. prepares later work while GPU runs .-> F
```

**Prefill** processes the prompt. Its larger matrix operations can reuse model
weights across many tokens. Prefix caching lets it skip an already-computed
prefix, although the cached context still participates in subsequent attention.

**Decode** generates additional tokens. Without speculation, each active request
usually advances one token per step. The engine groups requests into a batch.
At low concurrency, many kernels are small, so launch overhead, weight traffic
and communication can dominate. Higher concurrency can improve weight reuse,
while making each user's token interval longer.

**Chunked prefill** divides a large prompt into smaller GPU forwards. This helps
control scheduling and memory pressure. Too-small chunks can create more launches
and repeated overhead. Too-large chunks can increase latency for waiting decode
work. Our current chunk size is 512 tokens; it is a setting to study, not a
universal optimum.

Within a MiniMax decoder layer, the main work includes normalization, attention
projections, attention/index selection, output projection, the feed-forward
network, and cross-GPU reduction. Sparse MoE layers route tokens to selected
experts and also run a shared expert. Not every layer has the same attention or
feed-forward structure.

## 3. What “Speed of Light” means

Here, Speed of Light (SoL) means approaching the hardware limits for a specified
workload. It does not mean that selecting TokenSpeed automatically reaches them.

A useful first approximation for a kernel is:

```text
compute lower bound = required operations / achievable operations per second
memory lower bound  = transferred bytes / achievable memory bytes per second
kernel lower bound  ≈ max(compute lower bound, memory lower bound)
```

This is a starting model. Launches, synchronization, dependencies and
communication can add time. Some costs overlap, so blindly summing every device
duration can also overestimate wall time. Use achievable rates for the actual
datatype and access pattern, rather than assuming the advertised peak.

For example, a hypothetical kernel reading 100 GB at an achievable 5 TB/s needs
at least about 20 ms for that traffic. This is an illustrative calculation,
not a MiniMax measurement or a specification for either machine.

Four questions help classify a slow path:

1. Is the GPU waiting for the CPU to launch or prepare work?
2. Are kernels waiting on memory traffic rather than doing useful arithmetic?
3. Are ranks waiting on cross-GPU communication or synchronization?
4. Is the engine doing avoidable work, such as rereading intermediates or
   recomputing an available prefix?

The answer determines the optimization. A faster matrix kernel will not fix an
idle gap caused by the CPU. More concurrency will not necessarily improve
per-user latency. An additional stream will not necessarily reduce wall time.

## 4. Which TS paths are engaged in our MiniMax integration?

“Enabled” means the selected configuration/source permits a path. “Observed”
means logs or a trace confirm execution. “Measured improvement” requires a
controlled before/after experiment. These are different levels of evidence.

| Mechanism | Why it can help | Current evidence |
| --- | --- | --- |
| Native scheduler/control path | Keeps request lifecycle and scheduling off the Python execution thread | Native Rust host and C++ scheduler are used |
| CPU/GPU scheduling overlap | Plans later work while a GPU forward is outstanding | Enabled; resolved overlap depth is 1 for our aggregated serving configuration |
| Decode graphs | Replays captured operations with fewer host launches | Enabled on MI355X; capture is logged and the graph configuration improves throughput |
| Prefill graphs | Reduces host launches for prompt chunks | Fresh MI350X TP8 validation logs actual replay; the later MI355X TP4 full-graph result below also completed. Earlier tables used eager prefill. |
| Combined Q/K/V and index projections | Uses fewer separate projections and intermediate operations | Wired into MiniMax's sparse attention layers |
| Fused index normalization and RoPE | Combines adjacent transformations | Used by the MiniMax indexer path |
| Iris communication fusion | Combines eligible cross-GPU reduction and adjacent operations | Enabled, Iris initialized on each rank; per-shape kernel timings remain to be validated |
| Shared-expert stream overlap | Could run shared and routed branches concurrently | **Serialized during HIP graph capture by TS's StreamFork implementation** |
| Routed finalization plus shared-output addition | Could avoid a separate addition/temporary | The existing fused finalizer is NVIDIA-only; our AMD path uses a separate addition |
| Native 4-bit expert execution | Could reduce weight traffic and change arithmetic throughput | Not in the current TS baseline: expert weights are converted to MXFP8 at load |
| Compressed KV cache | Reduces attention-cache storage and traffic | Current TS baseline uses BF16 KV |
| Whole-layer monokernel | Executes much of a decoder layer in one persistent launch | Our MiniMax decoder does not use this path |
| DSpark | Generates candidate tokens and verifies multiple positions together | Disabled in the validated baseline; AMD integration remains unverified |
| Prefix caching | Reuses prompt computation | About 69.995% reuse in the historical fixed-length workload; 98.4375% in the fresh repeated-8K serving check. Different tests. |

### A useful correction: two kinds of overlap

CPU/GPU scheduling overlap is enabled. Shared-expert stream overlap is a
different mechanism. MiniMax passes an alternate stream into its MoE block,
but [StreamFork](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/utils/cuda_stream.py) explicitly
keeps branches on the capturing stream during HIP graph capture. The source
documents costly cross-queue synchronization as the reason for this policy.

An earlier source review stopped at the caller and described this as graph
overlap. Following the call into the helper showed the AMD-specific restriction.
This is why an optimization flag or a function name alone is insufficient proof.
Removing that guard would require correctness tests and MI355X evidence that
the additional synchronization costs less than the overlap saves.

Also, a `CUDA` name in PyTorch APIs does not imply NVIDIA-only execution:
`torch.cuda` is also used on ROCm. Actual platform guards decide portability.
The routed/shared finalizer has such a NVIDIA-only guard; graph APIs themselves
do not make the same restriction.

## 5. Our measured MI355X results

The first table is the historical TP8 baseline, not the latest TP4 result.
These results use TP8, fixed 8,192-token input, 1,024-token output, 5,734 shared
prefix tokens, MXFP8 experts, BF16 KV, no speculation, decode graphs and eager
prefill. Each point submits for 300 seconds, then drains requests. Reported
throughput includes the drain time. All requests in the completed points succeeded.

| Concurrency | Output tokens/s | Output tokens/s/GPU | Decode tokens/s/user | Mean TTFT, ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 117.2278 | 14.6535 | 124.6883 | 529.66 |
| 8 | 617.8794 | 77.2349 | 93.1966 | 2269.91 |
| 16 | 903.6767 | 112.9596 | 73.8007 | 4238.04 |
| 32 | 1145.2016 | 143.1502 | 50.2260 | 8179.65 |
| 64 | 1388.8731 | 173.6091 | 33.0797 | 16054.14 |

Sources: [C1/C8 run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47128196816)
and [C16/C32/C64 run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47137171663).
TP4 measurements are separate and must not be inferred by dividing TP8 time.

Before decode graphs, C1 was 10.9889 output tokens/s and C8 was 83.0640.
The graph configuration therefore improved C1 by 10.67x and C8 by 7.44x.
This enables existing TS functionality. It is not an original kernel speedup,
and it does not establish a speedup over vLLM.

### Completed TP4 baseline

[Run 47142252399](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47142252399)
completed successfully on MI355X at 16:41 UTC on December 3. It uses the same
8K/1K workload, 69.995117% measured prefix reuse, decode graphs and eager prefill,
with four GPUs. Each point submits for 300 seconds plus drain. All 1,135 requests
succeeded; no benchmark request failed.

| C | Input tokens/s (including cached) | Output tokens/s | Output tokens/s/GPU | Decode tokens/s/user | TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 821.21 | 102.6514 | 25.6628 | 108.3424 | 530.60 |
| 8 | 4198.71 | 524.8389 | 131.2097 | 77.1010 | 2332.68 |
| 16 | 6137.84 | 767.2303 | 191.8076 | 60.1323 | 4313.05 |
| 32 | 7961.33 | 995.1667 | 248.7917 | 41.6840 | 8299.49 |
| 64 | 10030.56 | 1253.8203 | 313.4551 | 28.4819 | 16187.40 |

At C64, TP4 retains 90.28% of the TP8 instance throughput using half as many GPUs,
so output tokens/s/GPU is 80.55% higher. This is a tensor-parallel configuration
comparison; it is not evidence of a new kernel optimization.

TP4 C64 is 39.80% of SA's reported per-GPU output rate. Matching TP removes one
mismatch, but the large differences in input length, prefix reuse, precision and
speculation remain; this is not a controlled engine comparison.

### Completed TP4 full-graph validation

[Run 47148718646](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47148718646)
passed on the combined PR source at `ead309e79`. All 64 kernel/model checks,
three chat checks, and 760 benchmark requests completed successfully. Workload,
precision, prefix reuse, and per-point submission duration match the table above.

| C | Input tokens/s (including cached) | Output tokens/s | Output tokens/s/GPU | Decode tokens/s/user | TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 4946.13 | 618.2660 | 154.5665 | 83.8223 | 1031.68 |
| 64 | 15081.74 | 1885.2177 | 471.3044 | 37.3552 | 7187.05 |

C64 output throughput improved **50.36%** over the earlier TP4 baseline.
The run also changes the upstream base and enables 512-token prefill graphs;
it does **not** isolate either cause or demonstrate an original kernel speedup.
Prefill graph routing is visible in the saved server log.

At C64 this reaches **59.85% of SA's per-GPU output rate**. This remains a
comparison of different workloads, weight/KV precision, cache reuse and
speculation settings. It is not a controlled engine comparison.

### Read these metrics correctly

- Total output tokens/s measures useful generated output across the instance.
- Output tokens/s/GPU divides that total by the GPUs allocated to the instance.
  This accounts for GPU count, not differences in workload or precision.
- Decode tokens/s/user describes the interval between a user's generated tokens.
  It excludes time to the first token and is not total throughput/concurrency.
- TTFT includes queueing and prompt processing before the first response token.
- Input throughput can include cached tokens. It is not the rate of newly
  computed prompt tokens unless the report explicitly excludes cache hits.

The table illustrates a common tradeoff: total output throughput rises with
concurrency, while per-user decode speed falls and TTFT grows. Choose the metric
that matches the intended service, rather than picking the largest number.

## 6. Why the SA comparison needs care

For the complete path-by-path comparison, source links and adaptation plan,
read [vLLM versus TokenSpeed](minimax-vllm-vs-tokenspeed.md).

The [SA reference](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45233004275/attempts/1)
uses TP4, agentic replay, a Quark checkpoint, native A4W4 routed experts, NVFP4
attention/index KV, CPU offload and DSpark with three drafts. Its speculative
configuration sets **synthetic acceptance length 2.88**. This is not measured
natural acceptance.

At C64, SA reports 3,150.12 output tokens/s, or 787.53 per GPU. Mean lengths are
143,806.55 input and 1,009.88 output tokens, with about 96.864% GPU+CPU prefix hit.

| Same concurrency | SA TP4 output tokens/s/GPU | TS TP8 output tokens/s/GPU | TS/SA ratio |
| --- | ---: | ---: | ---: |
| C8 | 117.4875 | 77.2349 | 65.7% |
| C64 | 787.53 | 173.6091 | 22.0% |

These ratios compare reported numbers; they do not isolate engine efficiency.
Concurrency is matched, but input lengths, prefix reuse, precision, speculation
and TP still differ. Never present a TS C8 versus SA C64 ratio as a matched test.
Never divide SA throughput by 2.88 to manufacture a target-only estimate:
drafting, verification, memory and scheduling costs do not scale that way.

For a controlled comparison, hold GPU type/count, workload and client,
concurrency, cache reuse, output limits, sampling and measurement window fixed.
For an engine-only comparison, also match precision/checkpoint and speculation
policy. If comparing each stack's best configuration, report those differences
explicitly and require comparable answer quality and latency constraints.

vLLM also uses graphs, fusion and prefix caching. TS's architecture provides
opportunities; enabled features alone do not establish an advantage.

## 7. The server settings that choose our paths

The historical TP8 and initial TP4 MI355X baselines use the command below,
with the appropriate TP argument. The later TP4 full-graph run replaces the
prefill flag as shown afterward. The fresh MI350X TP8 command is saved in
[the validation guide](minimax-amd-bringup.md#validated-ts-command).

```bash
ts serve /path/to/MiniMax-M3.1-Flash \
  --served-model-name minimax-m3.1-flash \
  --host 127.0.0.1 --port 8080 \
  --tensor-parallel-size 8 \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --attention-backend triton --moe-backend aiter_mxfp8 \
  --max-model-len 10240 --max-total-tokens 655360 \
  --max-num-seqs 64 --chunked-prefill-size 512 \
  --disable-prefill-graph \
  --max-cudagraph-capture-size 64 \
  --cudagraph-capture-sizes 1 2 4 8 16 32 64 \
  --enable-prefix-caching --disable-kvstore \
  --allow-reload-forward --enable-nan-detection \
  --enable-metrics --metrics-port 8081 --trust-remote-code
```

For `full_graph`, replace `--disable-prefill-graph` with:

```text
--prefill-graph-max-tokens 512 --prefill-graph-capture-token-sizes 512
```

The TS runtime is installed from our branch into an image based on
`vllm/vllm-openai-rocm@sha256:dcc099d8f37cbc3bbf504b88122592e82f86999789e8fb06204601faea6de487`.
Using a vLLM base image supplies dependencies; `ts serve` still runs TokenSpeed.

The stock benchmark client is `evalscope perf`, pinned to EvalScope 1.15.1.
The [benchmark wrapper](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/test/ci_system/minimax_amd_benchmark.py) records the
exact invocation, generated token-ID dataset, server counters and results.
The [path-check client](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/test/ci_system/minimax_amd_paths.py) uses bounded
requests for functionality checks; it does not run a throughput sweep.

### Exact SA reference command

SA image:

```text
vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1@sha256:f8e8ab239e5edb7c3070c5802fc7fc0cbb889513bf81183dfc98ce1c77e1dfe1
```

Performance-relevant environment from the reference job:

```bash
export DEBUG_HIP_DYNAMIC_QUEUES=0
export DEBUG_HIP_IGNORE_STREAM_PRIORITY=0
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_MOE=1
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_USE_V2_MODEL_RUNNER=1
```

The single-instance TP4 C64 server command, reformatted from the job log:

```bash
vllm serve amd/MiniMax-M3.1-Flash-Quark-MXFP4 \
  --served-model-name amd/MiniMax-M3.1-Flash-Quark-MXFP4 \
  --host 0.0.0.0 --port 8000 --device-ids 0,1,2,3 \
  --tensor-parallel-size 4 --moe-backend aiter \
  --kv-cache-dtype nvfp4 --block-size 128 \
  --attention-config '{"indexer_kv_dtype":"nvfp4","indexer_decode_cp":true}' \
  --compilation-config '{"max_cudagraph_capture_size":2048}' \
  --enable-dbo --dbo-decode-token-threshold 32768 \
  --dbo-prefill-token-threshold 16384 \
  --max-model-len 1048576 --max-num-batched-tokens 32768 \
  --max-num-seqs 128 --gpu-memory-utilization 0.9 \
  --enable-prefix-caching --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":1349000000000,"lazy_offload":false,"cpu_lru_eviction":true}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":2.88}' \
  --enable-batch-sharded-sampling --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser minimax_m3 \
  --reasoning-parser minimax_m3 --renderer-num-workers 8 \
  --language-model-only --disable-uvicorn-access-log --trust-remote-code
```

The image's logs confirm custom `amd_kernels` routes. The `aiter` backend flag
alone does not describe every selected kernel. Likewise, NVFP4 cache storage
does not imply that attention performs all arithmetic in FP4.

## 8. Correctness means the whole model lifecycle

There are several independent questions:

1. **Numerical correctness:** do conversion, routing, attention, expert output
   and communication match their reference within justified tolerances?
2. **Serving correctness:** can the real checkpoint start at TP4/TP8, prefill,
   decode, batch, stream, respect limits, reuse prefixes and retire requests?
3. **Lifecycle correctness:** do cancellation, cache reuse, repeated runs and
   affected memory release/resume paths leave the engine usable?
4. **Model accuracy:** do generated answers remain accurate on a pinned evaluation?
5. **Performance correctness:** are the reported lengths, concurrency, cache
   reuse, completed requests, elapsed time and GPU count actually what we intended?

The [MI350X TP4 smoke accuracy run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47143694345)
passed 29/32 GSM8K questions (90.625%), with no answers reaching the output cap.
That is only a smoke test. The full **1319-question** evaluation passed on
[MI355X TP4](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47159682435):
**1271/1319 strict =96.3609%**, **1270/1319 flexible =96.2851%**.
The full evaluation uses five-shot prompting, greedy decoding, a 16384-token output cap and
SA's pinned evaluator/task. SA's corresponding gate is >=90% for both strict
and flexible extraction; the reference scored 1270/1319 and 1269/1319.
All 1319 question and prompt hashes match the SA reference; the output
scores were independently reproduced from the saved samples. TS answered
15 questions correctly that SA missed, and SA answered 14 that TS missed.
A one-question total difference is not evidence of superior accuracy, and
the server weight/KV precision and speculation settings differ.
TokenSpeed has no universal published
MiniMax GSM8K floor; maintainers can require model-specific calibration.

NIAH (needle-in-a-haystack) tests retrieval of a planted fact at different
positions in a long prompt. It can reveal long-context/cache/position errors,
but it does not test broad reasoning quality and does not replace GSM8K.
No NIAH prerequisite was found in TokenSpeed's checked contribution rules or
eval configurations. A useful bounded follow-up would use 8K/32K/128K contexts,
10%/50%/90% needle depths and a fixed seed set, with exact answer checks and
actual token counts recorded. Only report lengths actually tested successfully.

Random token prompts are useful for controlled execution loads; they cannot
measure answer quality. A passing kernel test cannot prove that the server
selected that kernel. A successful HTTP response cannot prove model accuracy.

The `paths` workflow phase checks repeated-prefix reuse, streaming completion,
mixed input/output lengths at C8/C64, context-limit rejection, client disconnect
retirement, subsequent generation and prefill replay when requested. Results
passed on fresh MI350X TP8 [run 47753581538](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47753581538):
64 kernel/model tests, three chat-answer checks, eight serving checks, both
runtime guards set to `error`, and clean exit of all eight schedulers. This
does not rerun full GSM8K on the refreshed upstream base. This suite is
not yet a complete model-lifecycle certification; it complements numerical,
accuracy and memory-lifecycle tests.

## 9. How to investigate an optimization

Use this sequence: **workload → selected path → valid profile → source review →
one change → correctness → MI355X measurement**.

First pin the command, commit, image and checkpoint. Record the actual request
lengths and cache reuse. Then follow the call from model code to kernel registry,
selected implementation and platform guards. Inspect the exact shape and dtype.

A useful trace must contain real GPU kernel events from the relevant ranks and
both prefill and decode. CPU spans named after an operation are not GPU timings.
Our earlier full MI355X capture contained CPU events but no GPU kernels, so it
cannot produce a valid GPU Top 10. Successful small MI350X probes do not prove
the full MI355X collector works. Repairing JSON syntax cannot recover missing events.

For each leading cost, write down the hypothesis before changing code:

| Observation | Hypothesis | Experiment |
| --- | --- | --- |
| Gaps between short kernels | CPU launch overhead dominates | Compare eager and graph execution with identical work |
| Extra routed/shared addition | Intermediate write/read is avoidable | Evaluate an AMD fused finalizer with numerical and lifecycle tests |
| Many 512-token prefill forwards | Chunking and launch overhead matter | Validate graph replay and alternative chunk sizes, then measure on MI355X |
| Heavy expert traffic | Current expert format/path is limiting | Inspect native FP4 semantics and layout before implementing a new path |
| Expensive sparse index/attention | Portable implementation leaves AMD opportunities | Profile index selection and attention separately; inspect tiling and fusion |

These are hypotheses, not promised speedups. Kernel percentages use summed
kernel durations and do not necessarily equal fractions of wall time when
operations overlap. Separate prefill/decode profiles also need workload weighting
before predicting an end-to-end gain.

Use open/closed PRs to avoid duplicate work or identify necessary prerequisites.
Choose the optimization from measured costs and source review. Keep attribution
when existing work is needed. A narrowly supported configuration improvement is
valuable, but label it separately from an original kernel implementation.

## 10. A practical source-reading order

| Read | Look for |
| --- | --- |
| [MiniMax model](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/models/minimax_m3.py) | Layer construction, fused QKV/index projections, expert semantics, weight loading |
| [Base decoder layer](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/models/base/decoder_layer.py) | Attention/MLP sequencing and communication boundaries |
| [MoE block](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/layers/moe/block.py) | Routed/shared branches, finalization, stream scope |
| [Stream helper](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/utils/cuda_stream.py) | The HIP graph restriction on branch overlap |
| [MoE expert wrapper](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/layers/moe/expert.py) | Kernel capabilities and NVIDIA-only deferred finalization |
| [Native host bridge](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/engine/rust_host.py) | Control/data-plane boundary and selected execution configuration |
| [Scheduler setup](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/engine/scheduler_utils.py) | Overlap depth, admission and cache limits |
| [Forward step](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/execution/forward_step.py) | Capture sizes, graph selection, metadata refresh and replay |
| [Event-loop design](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/design/event-loop.md) | Which thread owns what, outstanding work and completion handling |
| [Unified decode design](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/design/unified_path.md) | Shared metadata and buffer contracts across eager and graph execution |
| [Monokernel design](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/design/monokernel.md) | Why whole-layer execution needs model-specific integration |

For each function, ask: **what tensors enter, what shapes/dtypes do they have,
what work is launched, and what condition selects a different path?** Follow
helpers and provider capabilities before concluding that an optimization runs.

## 11. Exercises using our results

1. Recalculate C64 output throughput per GPU: `1388.8731 / 8 = 173.6091`.
2. Explain why C64 total throughput increases while per-user speed decreases.
3. Compute the C8 graph gain: `617.8794 / 83.0640 ≈ 7.44`. Explain why this
   does not establish a 7.44x improvement over vLLM.
4. Trace `alt_stream` from MiniMax into `MoEBlock`, then `StreamFork.scope`.
   Find the condition that changes the behavior on HIP graph capture.
5. Read the SA/TS comparison and name at least four differences that remain
   after dividing throughput by GPU count.
6. Choose one hypothesis above. Write the expected observable change, the
   correctness check, and the measurement that would disprove the hypothesis.

The habit to build is separating what the code supports, what this configuration
selects, what the GPU actually executes, and what measurably improves the service.
