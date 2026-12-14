# SGLang: request execution, prefix reuse, and the code behind them

**SGLang's serving runtime turns requests into continuously scheduled GPU work,
with prefix-cache reuse and overlap as important parts of the system.** Its
frontend programming features and its serving runtime are related but distinct.
This guide focuses on the runtime, usually called **SRT** in source paths.

Companions: [vLLM execution and coding](vllm-execution-and-coding-guide.md),
[TokenSpeed execution](tokenspeed-execution-and-coding-guide.md), and
[MiniMax fundamentals](minimax-amd-execution-guide.md).

GIFs illustrate changing state; the architecture map remains a static reference.
Playback is deliberately slow and uses toy values, not measured GPU timings.
Shared animations teach the concept; the linked source explains this framework's
specific ownership and execution rules.

## Reading map and source version

Read sections 1–4 for the request loop, 5–10 for cache/model/kernel execution,
and 11–15 for debugging, comparisons, and coding exercises.

Source was inspected on December 11, 2026 at upstream SGLang revision
[`17f75650225b8be206dac66ca6f628fb5ba25f7a`][revision]. Links pin that revision.
This is a source-based guide. **We did not run SGLang GPU validation or a
MiniMax performance comparison while preparing it.** Available source paths
are not proof that every feature combination is supported on MI350X/MI355X.

## 1. The same restaurant, a different order-management system

The HTTP/frontend layer receives the order. The tokenizer manager translates
it into token work. The scheduler combines requests, manages prefix reuse,
and selects the next batch. The model worker/runner prepares and executes the
GPU work. Output handling and detokenization turn token IDs into client text.

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 28, "nodeSpacing": 40, "rankSpacing": 50}, "themeVariables": {"fontSize": "18px"}}}%%
flowchart TD
    A["Client"] --> B["HTTP and API handling"]
    B --> C["TokenizerManager"]
    C --> D["Scheduler"]
    D <--> E["Prefix cache<br/>and memory pools"]
    D --> F["ScheduleBatch"]
    F --> G["TP worker<br/>and ForwardBatch"]
    G --> H["ModelRunner"]
    H --> I["Model and<br/>selected kernels"]
    I --> J["Sampling<br/>and batch results"]
    J --> D
    D --> K["Output<br/>and detokenization"]
    K --> C
    C --> A
```

This is a logical path. Process counts and communication arrangements vary
with tokenizer workers, TP/DP/PP, disaggregation, and deployment configuration.

| Component | What to learn first |
| --- | --- |
| [HTTP server][http] | Routes, startup, and request/response ownership. |
| [TokenizerManager][tokenizer] | Input preparation, per-request state, asynchronous replies. |
| [Scheduler][scheduler] | Admission, batching, cache coordination, result processing. |
| [TP worker][worker] | The scheduler-to-model-execution boundary. |
| [ModelRunner][runner] | Model loading, attention metadata, graph eligibility, forward work. |
| [DetokenizerManager][detokenizer] | Stateful token-to-text conversion. |

## 2. Startup: flags become a concrete execution path

Begin with [server arguments][args], the HTTP server, and model runner. The
deployment chooses model/tokenizer, precision, parallelism, cache capacity,
attention and MoE providers, graph behavior, and speculative options.

Startup initializes communication, loads and shards the checkpoint, creates
memory pools, prepares backends, warms kernels, and captures eligible graph
shapes. Some of that work is lazy or configuration-specific. Read timestamps
to distinguish file loading, compilation, capture, and readiness.

Keep these identities in your experiment record:

```text
source/image revision
checkpoint and tokenizer revision
hardware and distributed layout
weight / activation / KV / index-state formats
resolved attention / GEMM / MoE / speculative paths
```

The last line is especially important. A command-line preference is an input
to selection; the selected execution path is the evidence of what ran.

## 3. From messages to a scheduler request

[TokenizerManager.generate_request][tokenizer] is a useful entry point.
Input handling validates the request, applies the appropriate template or
multimodal processing, tokenizes, and forwards prepared work. Request state
tracks asynchronous delivery and completion.

The [request representation][request] connects prompt/output tokens, limits,
sampling parameters, finish state, and cache-related information. When reading
it, distinguish the logical conversation from the suffix that still needs
computation after a prefix hit.

The output path must preserve stop conditions, logprobs, streaming boundaries,
and cancellation. Token boundaries are not necessarily character boundaries.
A detokenizer can need more token context before emitting a valid text fragment.

**Analogy:** the order ticket contains the whole meal, but the kitchen may need
to cook only the part that is not already prepared. The complete input length
and the newly computed token count therefore are different metrics.

## 4. The scheduler loop and overlap

Read `event_loop_normal`, `event_loop_overlap`, `get_next_batch_to_run`,
`run_batch`, and `process_batch_result` in the [scheduler][scheduler].

The normal loop roughly does:

```text
receive requests
choose the next batch under policy and memory limits
execute the batch
process its result and update request/cache state
repeat
```

The overlap loop pipelines eligible CPU work and GPU execution. It can prepare
and issue later work while earlier results are still in flight, processing
results at the required dependency boundary. It does **not** let the model
consume a genuinely unknown next token without the mechanism needed to resolve
that dependency.

![Eligible CPU preparation overlaps GPU work; results must be ready before dependent work or state commit.](assets/cpu-gpu-overlap.gif)

This toy timeline shows eligible preparation, not the full overlap mechanism
or measured framework timings. Read the in-flight queue and early-result
processing conditions for the exact path.

### Prefill, decode, and chunking

Prefill processes new prompt positions. Decode extends cached sequences.
Chunked prefill bounds how much prompt work is admitted at once. Mixed batches,
speculative verification, and disaggregated roles add other forward modes.
See [forward modes][modes] and [ScheduleBatch][batch].

For C16, the client can hold sixteen outstanding requests while fewer than
sixteen execute on the GPU. Reasons include KV capacity, running-request limits,
chunk admission, request dependencies, and scheduler policy.

More batch capacity can improve throughput, but it can also increase queueing,
padding, cache pressure, or per-step latency. Tune against the objective:
latency under a target load, or maximum throughput under a latency bound.

## 5. Radix prefix caching: the library-catalog explanation

Imagine three token sequences:

```text
A: [10, 20, 30, 40]
B: [10, 20, 30, 50]
C: [10, 20, 60]
```

A radix structure can represent the shared start and branches:

```text
root
  └─ [10, 20]
       ├─ [30]
       │    ├─ [40]
       │    └─ [50]
       └─ [60]
```

Labels represent token spans, not physical tensor allocations. Cached values
refer to reusable KV/state locations. Matching the longest compatible resident
prefix reduces the new prompt work. Insertion can split a node; reference
management protects active content; eviction reclaims eligible cached content.

Read [RadixCache][radix] for the concrete data structure and
[UnifiedRadixCache][unifiedcache] for the newer unified cache path. The inspected
codebase contains multiple cache implementations and feature-specific layouts.
Verify the selected cache at startup instead of assuming an older RadixCache
tutorial describes every active configuration.

![Seven identical resident positions are reused; three new suffix positions need computation, and decode still reads history.](assets/prefix-reuse.gif)

The token strip illustrates reuse; the radix tree above explains how prefixes branch.

### Five conditions for a real reuse win

1. The relevant token prefix is identical under compatible model/state identity.
2. The cache supports the required granularity and state type.
3. The state is resident or can be restored successfully.
4. Ownership prevents eviction or overwrite while the request uses it.
5. The avoided computation is worth more than lookup/transfer overhead.

Adapters and multimodal inputs can affect identity. Two prompts with similar
meaning are not interchangeable prefixes. Reusing the KV of a semantically
similar but token-different prompt changes the model computation.

**RadixAttention does not mean dense attention over old context disappears.**
Prefix reuse avoids rebuilding old KV. A new query still reads its relevant
history. Sparse attention changes which history is used; that is a separate
model/backend property.

### Prefix hit percentage is not one universal quantity

Suppose 70% of input token IDs are intentionally shared. Actual device-cache
reuse can be lower because of eviction, boundary alignment, namespace, and
residency. A hierarchical cache might count a host hit differently. Record
the metric's numerator, denominator, and tier before comparing frameworks.

## 6. Memory pools and hierarchical caching

[Memory pools][pools] hold request/token mapping and device cache storage.
The pool maps are how a logical token position finds its stored state. Attention
kernels consume the corresponding mapping/metadata; they do not search the
prefix tree themselves for each arithmetic operation.

| State | Logical role | Common failure if changed incorrectly |
| --- | --- | --- |
| Request-to-token mapping | Which slots belong to a request's positions | Attention reads another request's data. |
| Token/KV storage | Actual cached vectors and layout | Wrong dtype, stride, scale, or alignment. |
| Prefix-cache node/reference | Which content is reusable and protected | Reuse after eviction or a leaked reference. |
| Batch metadata | Which rows/lengths this forward uses | Incorrect masks or writes from padded rows. |

Use the standard full-attention estimate as a starting point:

```text
KV bytes ≈ tokens × 2 × layers × KV heads × head dimension × element bytes
```

Then replace it with the actual model/cache specification for MLA, sparse
indexing, sliding windows, recurrent state, quantized scales, and TP layout.
Cache capacity is not simply `free VRAM / checkpoint dtype`.

[HiCache design][hicache] explains hierarchical cache storage and movement.
A lower-tier hit saves recomputation only after the relevant state is made
available to device execution. Transfer overlap needs correct events and
ownership; a host-cache flag alone does not establish a performance gain.

**Retraction** handles pressure by removing active work under a defined recovery
policy. Investigate repeated retraction when throughput oscillates. Increasing
request capacity without increasing usable KV can make that behavior worse.

## 7. ScheduleBatch becomes ForwardBatch

[ScheduleBatch][batch] describes work as the scheduler sees it. The
[TP worker][worker] and [forward-batch representation][forward] prepare the
model-facing view. That includes token rows, positions, sequence lengths,
cache locations, attention metadata, and sampling information.

| Scheduler perspective | Runner perspective |
| --- | --- |
| “These requests can advance.” | “These are the packed input rows.” |
| “This prefix is already available.” | “These cache locations provide the history.” |
| “This request is extending or verifying.” | “Use this forward mode and metadata.” |
| “These results are accepted/finished.” | “Return aligned token IDs, logprobs, and state updates.” |

The [ModelRunner][runner] chooses a compatible execution route and invokes the
model. In this revision, `_forward_raw` checks decode/prefill graph eligibility
and dispatches the corresponding execution path. Older source walkthroughs may
show a different file decomposition.

## 8. Follow a model layer and its kernels

Begin with [Llama][llama]. Identify embedding, decoder layer, QKV projection,
position encoding, attention, output projection, residual, normalization,
FFN, final norm, and vocabulary projection. Then inspect the model registry
and the architecture you want to modify.

The matrix reminder is `X[T,H] × W[H,N] → Y[T,N]`. Prefill supplies many token
rows; low-concurrency decode supplies few. The same projection can therefore
need different tiling or implementations in the two regimes.

[Linear layers][linear] include distributed and quantized behavior. The
[attention backend interface][attention] separates shared attention contracts
from implementations. MoE adds routing, expert work, and combine/communication.

Selection depends on model architecture, hardware, shapes, dtype, layouts,
and configured capabilities. FlashAttention, FlashInfer, Triton, AITER, or
another library being installed does not show which provider executed a
particular request. Check initialization, resolved backend, dispatch, and trace.

On AMD, examine the chosen ROCm path and its supported shapes/formats. A CUDA
kernel or NVIDIA-specific fused path cannot be assumed available on MI35X.
Likewise, successful startup does not prove that all later context lengths or
batch sizes remain on the intended optimized path.

## 9. Graphs, compilation, and launch overhead

The inspected revision separates [decode graph execution][decodegraph] and
[prefill graph execution][prefillgraph]. ModelRunner evaluates compatibility
before using the selected runner.

Graph replay reuses an execution structure. Compilation can optimize how
operations are implemented. Fusion reduces intermediates or kernel boundaries.
Overlap hides some exposed CPU or communication time. These benefits are
related but are not interchangeable measurements.

| Change | Regression cases to test |
| --- | --- |
| Persistent metadata buffer | Refresh, graph replay, multiple live batch sizes. |
| Batch padding | Inactive rows, zero-length/idle participation, output alignment. |
| Attention backend | Eager and graph paths, long history, cached prefix, tails. |
| CPU/GPU overlap | Completion ordering, aborts, late results, memory reuse. |
| New dtype/layout | Loading, scales, cache writes/reads, distributed shape changes. |

Profiling must capture actual GPU events. Time around a Python call can measure
only queued submission. Conversely, synchronizing every iteration to simplify
timing destroys overlap and changes the production performance path.

![Separate launches become one graph replay; every replay still performs GPU work with refreshed inputs.](assets/graph-replay.gif)

## 10. Sampling and speculation

Read the [sampler][sampler] and the selected [speculation implementation][spec].
Sampling converts logits into token decisions under temperature, truncation,
penalties, grammar, and stop rules. Its state must stay aligned with requests
as batches change.

Speculation has a draft, target verification, acceptance/correction, and state
commit. Cache reservations for proposed tokens are not all accepted output.
EOS, a rejected suffix, and partial acceptance must update tokens and cache
frontiers consistently.

```text
mean accepted length = committed tokens / verification rounds
```

That is one possible definition; inspect whether a reported metric instead
counts only accepted draft tokens or includes a bonus token. High acceptance
alone does not prove high throughput. Include draft and verification time,
memory overhead, and exposed coordination.

The codebase contains several speculative algorithms, including DSpark-related
modules. That does not establish which combinations are validated for MiniMax
on a particular AMD image. Confirm support and accuracy before a performance
claim.

![A greedy toy example accepts a draft prefix and a target correction; rejected positions are not committed.](assets/speculative-decoding.gif)

This is a greedy teaching example, not a description of every supported speculative algorithm.

## 11. Distributed and feature paths

| Feature | What changes | What stays essential |
| --- | --- | --- |
| TP | Weight/activation shards and collectives | Correct local layouts and synchronized participation. |
| DP | Requests routed to replicas | Load balance and compatible cache routing. |
| EP | Expert ownership and token exchange | Routing, combine semantics, expert balance. |
| PP | Layers assigned to stages | Tensor handoff and pipeline state. |
| P/D disaggregation | Prefill and decode on different workers | KV transfer, ownership, first-token handoff, readiness. |
| Multimodal | Encoders/features plus language inputs | Correct positions, token-feature alignment, prefix identity. |
| LoRA | Adapter-specific weights/work | Adapter identity and compatible caching/batching. |
| Structured output | Grammar-constrained sampling | Masks advance only with accepted tokens. |

Different topology and precision choices can explain a large throughput gap
without one framework being universally faster. Start comparisons with matched
workload and a fully documented configuration.

## 12. Debug one request before debugging every kernel

Follow the same request ID through tokenizer-manager state, scheduler admission,
batch membership, model output, completion handling, and frontend delivery.

| Symptom | First investigation |
| --- | --- |
| No generated output | Is it tokenizing, queued, prefilling, decoding, or waiting for transport? |
| Long TTFT | Prefix miss, admission, input length, prefill/transfer time. |
| Poor decode rate | Selected kernel shapes, graph eligibility, communication, CPU gaps. |
| Repeat prompt remains slow | Actual prefix match, residency, namespaces, eviction, host load. |
| Performance fluctuates with pressure | Retractions, cache copies, batch-size and arrival changes. |
| Wrong output only in graph mode | Metadata refresh, padding, stable-address assumptions. |
| Wrong output only after abort/reuse | Lifetime/refcount, stale state, delayed completion. |

For a profile, distinguish prefill, decode, draft, verification, transfer,
and collectives. Map the top kernels back through the selected backend.
Measure the critical path; overlapping kernel totals do not add up to elapsed
time. Use fixed-length A/B for diagnosis, then the intended agentic workload.

## 13. Translate your knowledge across all three frameworks

| Question | vLLM reference path | TS reference path | SGLang reference path |
| --- | --- | --- | --- |
| Who coordinates a round? | EngineCore and scheduler | Rust EventLoop and C++ scheduler | Scheduler normal/overlap loop |
| Who prepares GPU execution? | GPUModelRunner | DeviceHandle and ModelExecutor | TP worker and ModelRunner |
| Who owns prefix/cache policy? | KV manager, block pool, connectors | Prefix layer, allocator, coordinator | Selected radix/unified cache and pools |
| How are kernels reached? | Layers, quant methods, backends | Operation families and kernel registry | Layers, backends, providers |
| What makes results client-visible? | Engine/output/frontend processing | Result commit and gateway | Batch-result handling, detokenizer, frontend |

This is a navigation aid, not equivalence of APIs or guarantees. A scheduler
patch copied verbatim between these frameworks would ignore their different
ownership, overlap, and cache contracts.

## 14. Coding labs with clear stopping points

**Lab A — lifecycle.** Read a request through the normal loop, then the overlap
loop. Draw where results become valid and where resources can be freed. Find
an existing cancellation test under [scheduler tests][schedtests] and explain
the failure it protects against.

**Lab B — radix reuse.** Use [radix-cache tests][radixtests] to study identical
prefixes and diverging suffixes. Add a relevant missing boundary/eviction case
using the actual cache class. Verify protected entries survive active users
and reclaimable entries become available under pressure.

**Lab C — backend.** Follow a Llama attention call into the chosen backend.
Record shapes, dtype, positions, page mappings, and scale semantics. Validate
against a reference on a small case, then include a long cached prefix and an
irregular tail. Prove your implementation is selected before timing it.

**Lab D — overlap.** Study an existing regression case where a request finishes
or aborts while a result is in flight. Explain how the result still identifies
its owner. Any change must preserve behavior with supported overlap settings,
graph use, and batch-size transitions.

Use the current [contribution guide][contribute] and existing registered test
structure. Some tests require a server or GPU; read their setup before running.
The following searches are read-only and do not start a server:

```bash
git rev-parse HEAD
rg -n 'def event_loop_normal|def event_loop_overlap' python/sglang/srt/managers/scheduler.py
rg -n 'def get_next_batch_to_run|def process_batch_result' python/sglang/srt/managers/scheduler.py
rg -n 'def generate_request' python/sglang/srt/managers/tokenizer_manager.py
rg -n 'def forward|def _forward_raw' python/sglang/srt/model_executor/model_runner.py
rg -n 'class RadixCache|class UnifiedRadixCache' python/sglang/srt/mem_cache
```

## 15. Recall checklist

You understand the main execution path when you can explain these without a
framework slogan:

- Where a request waits before GPU work begins.
- What a radix node represents and where the actual KV tensor lives.
- Why prefix reuse saves prefill but leaves attention history reads.
- How ScheduleBatch and ForwardBatch serve different layers of the system.
- Which CPU work can overlap a forward and which dependency cannot be skipped.
- How graph padding, cancellation, and speculative rejection affect ownership.
- Which selected backend/kernel provides the measured performance on AMD.

To deepen vLLM expertise, repeat the same request and cache exercises in the
[vLLM coding labs](vllm-execution-and-coding-guide.md#16-four-coding-labs-in-increasing-difficulty).
The concepts transfer; the source contracts need to be learned in each framework.

## Pinned source links

[revision]: https://github.com/sgl-project/sglang/commit/17f75650225b8be206dac66ca6f628fb5ba25f7a
[http]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/entrypoints/http_server.py
[tokenizer]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/managers/tokenizer_manager.py
[scheduler]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/managers/scheduler.py
[worker]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/managers/tp_worker.py
[runner]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/model_executor/model_runner.py
[detokenizer]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/managers/detokenizer_manager.py
[args]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/server_args.py
[request]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/managers/req.py
[modes]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/model_executor/forward_mode.py
[batch]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/managers/schedule_batch.py
[radix]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/mem_cache/radix_cache.py
[unifiedcache]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/mem_cache/unified_radix_cache.py
[pools]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/mem_cache/memory_pool.py
[hicache]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/docs/docs/advanced_features/hicache_design.mdx
[forward]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/model_executor/forward_batch_info.py
[llama]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/models/llama.py
[linear]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/layers/linear.py
[attention]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/layers/attention/base_attn_backend.py
[decodegraph]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py
[prefillgraph]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py
[sampler]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/layers/sampler.py
[spec]: https://github.com/sgl-project/sglang/tree/17f75650225b8be206dac66ca6f628fb5ba25f7a/python/sglang/srt/speculative
[schedtests]: https://github.com/sgl-project/sglang/tree/17f75650225b8be206dac66ca6f628fb5ba25f7a/test/registered/scheduler
[radixtests]: https://github.com/sgl-project/sglang/tree/17f75650225b8be206dac66ca6f628fb5ba25f7a/test/registered/radix_cache
[contribute]: https://github.com/sgl-project/sglang/blob/17f75650225b8be206dac66ca6f628fb5ba25f7a/docs/docs/developer_guide/contribution_guide.mdx
