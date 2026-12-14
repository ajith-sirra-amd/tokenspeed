# TokenSpeed: how the execution system fits together

**TokenSpeed separates deciding what should run from touching GPU state.**
Understanding that boundary makes its Rust, C++, Python, and kernel code much
easier to read. Its performance techniques help only when the selected model,
hardware, and workload actually use them.

Read [model fundamentals](minimax-amd-execution-guide.md) for MiniMax's equations,
the [vLLM guide](vllm-execution-and-coding-guide.md) for shared serving concepts,
and the [SGLang guide](sglang-execution-and-coding-guide.md) for the third runtime.
The [MiniMax comparison](minimax-vllm-vs-tokenspeed.md) is a separate, dated
implementation audit.

GIFs illustrate changing state; the architecture map remains a static reference.
Playback is deliberately slow and uses toy values, not measured GPU timings.
Shared animations teach the concept; the linked source explains this framework's
specific ownership and execution rules.

## Reading map and source version

Read sections 1–4 for the request path, 5–9 for cache and execution contracts,
and 10–14 for performance investigation and coding exercises.

This guide was checked on December 11, 2026 against the working fork revision
[`e0ab02c1377533a2daf5a322f19139163c57fd3e`][revision]. It includes experimental
AMD integration work; it is **not an assertion that every change has merged
upstream**. Links pin the inspected source. Existing GPU results qualify only
their recorded revisions and configurations.

## 1. The restaurant analogy, with the real boundaries

The gateway takes orders and translates the menu. The control loop manages the
order board. The scheduler allocates preparation slots and stored ingredients.
The forward thread enters the kitchen. The model describes the recipe; kernel
providers implement the individual operations.

| Layer | Main implementation | Responsibility |
| --- | --- | --- |
| Gateway | SMG, launched by the TS CLI | HTTP, tokenization, rendering/parsing, client-facing protocol. |
| Control loop | Rust `ts-control` | Request/state coordination, planning, result commit, rank agreement. |
| Scheduler/cache policy | C++ `tokenspeed-scheduler` | Admission, ownership, prefix matching, resource transitions. |
| Data plane | Python host/device/executor | Ordered device work, tensors, cache copies, forwards. |
| Model | Python runtime model modules | Architecture, weights, projections, attention, FFNs. |
| Kernel boundary | `tokenspeed-kernel` | Operation contracts, implementation selection, GPU kernels/libraries. |

This is not “Python is gone.” Python still performs important model and device
work. TS moves coordination away from the GPU-issuing thread and reduces
overhead where the execution contract permits it.

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 28, "nodeSpacing": 40, "rankSpacing": 50}, "themeVariables": {"fontSize": "18px"}}}%%
flowchart TD
    A["Client"] --> B["SMG gateway"]
    B --> C["Direct ZMQ lane"]
    C --> D["Rust control loop"]
    D <--> E["C++ scheduler<br/>and cache ownership"]
    D --> F["Queued execution plan"]
    F --> G["Python forward thread"]
    G --> H["DeviceHandle<br/>and ModelExecutor"]
    H --> I["Model and<br/>kernel registry"]
    I --> J["GPU work<br/>and completion"]
    J --> D
    D --> K["Committed tokens"]
    K --> B
```

## 2. Startup and process ownership

Start with the [serve orchestrator][serve] and [engine entrypoint][entry].
`ts serve` orchestrates the SMG gateway and a headless engine. The gateway binds
its frontend sockets and engine ranks connect. Disaggregated deployments use
their role-aware orchestration rather than assuming one regular engine's
launch layout works for every role.

Within an engine rank, the [event-loop design][eventdoc] distinguishes:

| Thread | Holds/does | Important restriction |
| --- | --- | --- |
| Control thread | Scheduler, request states, frontend/control messages, rank coordination | Does not own or issue ordinary GPU work. |
| Forward thread | DeviceHandle, model executor, cache tensors, graph execution | Processes device operations in their required order. |
| Peripheral workers | Transport, tracing, storage, grammar, other services | Must not accidentally put slow I/O on the serving round. |

Replica ranks run coordinated scheduler state. With attention DP, different
replicas may have different request batches but still need compatible forward
participation for the wider distributed operation. An idle local batch does
not always mean that rank can skip every collective.

Startup loads the model, prepares distributed communication, resolves kernel
plans, allocates caches, warms eligible paths, and captures supported graphs.
Read startup logs as separate phases. A long compile is different from a
model-load stall or a gateway that cannot reach a ready worker.

## 3. One serving round

Read [EventLoop::round][loop], [HostDataPlane][host], [DeviceHandle][device], and
[ModelExecutor.execute_forward_op][executor]. A simplified round is:

1. Receive/relay requests and control messages in the required order.
2. Consume completed device/storage operations and update scheduler knowledge.
3. Ask the scheduler for an execution plan under the current resource limits.
4. Agree distributed batch metadata and prepare required per-round inputs.
5. Submit ordered cache work and the planned forward to the data plane.
6. When results are ready, commit accepted tokens and state transitions.
7. Send output and release resources whose remaining users have finished.

Real rounds also handle pause, transfer, recovery, and speculative state. The
plan is more than a list of token IDs: it can carry cache operations, admissions,
restores, aborts, and dependency information.

![Eligible CPU preparation overlaps GPU work; results must be ready before dependent work or state commit.](assets/cpu-gpu-overlap.gif)

**In-flight depth** allows work to overlap. Correctness must not depend on
depth being exactly one or two. A late result must refer to the admission and
state that produced it, not to whichever new request now occupies the same slot.

## 4. Scheduler: three capacities that are easy to confuse

Read the [scheduler contract][scheddoc] and [C++ implementation][scheduler].

| Resource | Analogy | Meaning |
| --- | --- | --- |
| Request row | Order number | Identity and per-request state while resident. |
| Execution slot/batch capacity | Active workstation | Workspace used by a forward. |
| KV capacity | Ingredient storage | Cached history and other registered state. |

The exact role matters. The inspected D-role scheduler has decode permits;
fused and prefill roles have their own limits. Do not treat a decode permit as
a universal extra counter for every deployment.

Admission is constrained by chunks and registered cache requirements. An
incomplete long prefill can affect which waiting work is admitted. A request
can therefore wait while GPU memory appears available: memory is only one
constraint, and logical ownership/reservations matter too.

**Retraction** means moving a request out of active residency so other work
can progress, while preserving the state required by its supported recovery
path. It is not merely clearing the request's pointers.

Cancellation, retraction, and finishing must respect forwards already in
flight. A page still being read or written cannot be handed immediately to a
different request without the defined ordering/fence.

![A finished request leaves a live batch and new work uses the available capacity; prompt chunks share a token budget with decode rows.](assets/continuous-batching.gif)

## 5. Cache: what is reusable versus where it lives

The [cache concepts document][cachedoc] deliberately separates logical tokens
from physical storage. Imagine a library catalog versus the shelves: the
catalog identifies the content; the storage system knows where its pages live.

| Concept | Question it answers |
| --- | --- |
| Prefix identity/matching | Which previously computed content is compatible? |
| Prefix granularity | At what token boundary is reuse represented? |
| Cache-group block granularity | In what logical units does this group allocate? |
| Kernel page size | What layout does this attention implementation consume? |
| Physical allocation | Where are this group's bytes stored? |
| Coordinator | Can all required groups be admitted consistently? |

**LCM** means least common multiple. When groups need compatible boundaries,
LCM-based accounting coordinates them. A reported LCM block is not universally
one fixed number of bytes or one attention page.

For example, logical groups with granularities 16 and 64 align at 64 tokens.
This says nothing by itself about whether their physical states occupy 16,
64, or some compressed number of storage units. Read the declared cache recipe.

The [prefix layer][prefix] owns reuse logic, the [allocator][allocator] owns
physical allocations, and the [coordinator][coordinator] connects admission
across groups. Python maps the resulting plan into tensor/page operations.

![Reuse seven compatible resident prefix positions, compute the new suffix, then read cached history during decode.](assets/prefix-reuse.gif)

### Cache tiers and transfer cost

Device memory is fast but finite. Host memory can retain more context; storage
tiers can retain still more. Lower tiers introduce movement and synchronization.
TS's L2/Host terminology refers to its cache subsystem, **not the GPU's hardware
L2 cache**. Confusing the two leads to incorrect bandwidth estimates.

```text
ideal copy time ≈ bytes transferred / effective link bandwidth
```

A 20 GB restore over an effective 40 GB/s path already needs about 0.5 seconds
before other costs. Some work may overlap, but it cannot make the bytes vanish.
For short uncached suffixes, restore overhead can dominate saved compute.

### Correct ordering matters as much as a fast copy

Before a page is reused, stores that need its old bytes must finish reading
them. A load must finish before its destination is consumed. Zeroing must not
erase a newly copied valid page. A cache hit can be published only under the
appropriate completion/ownership contract.

These rules explain why a “remove one wait” optimization can corrupt results
only under cancellation, pressure, or overlap. Test those cases deliberately.

## 6. Model execution and kernel selection

The model defines operations. The [kernel registry][registry] and
[selection logic][selection] choose implementations through operation contracts.
The runtime should use that boundary rather than importing a vendor library
directly at a model call site.

```text
model layer
  → operation family / KernelPlan
    → compatibility and selection rules
      → selected implementation
        → Triton/Gluon, native kernel, or optional library
```

A candidate must match more than the GPU name: input/output dtype, layout,
shape, scale semantics, hardware capability, and operation options all matter.
Provider registration does not prove the provider wins selection.

Read the [MiniMax model][minimax] from `MiniMaxM3SparseForCausalLM` through its
model, decoder layer, attention, indexer, and MoE block. Follow the
[weight loader][loader] and quantization preprocessing too: a checkpoint's
format is not necessarily its in-memory compute format.

For a projection `Y = XW`, inspect all three contracts:

| Contract | Example question |
| --- | --- |
| Mathematical | Is bias present? Where are scales applied? |
| Layout | Are weights packed/transposed? Are token rows padded? |
| Lifetime | Is output persistent, graph-owned, or temporary? |

An optimization that preserves `Y` in an isolated test can still violate
layout or lifetime assumptions in serving.

## 7. MiniMax sparse attention, in execution order

Use the [MSA backend][msa] alongside the model and the operation family
under [MSA kernels][msakernels]. MSA here means MiniMax sparse attention.

1. Project the token representation into attention and indexer inputs.
2. Apply the model's normalization and positional transforms in the correct order.
3. Write/update KV and index state using the registered cache layout.
4. Score candidate history blocks through the indexer.
5. Select blocks under the model's sparsity rules.
6. Run attention over the appropriate selected/history positions.
7. Project and combine the result with the residual stream.

Prefill has many query rows; decode has relatively few. They can use different
kernels while preserving the same model semantics. An indexer that launches too
few independent programs at long context can become slow even if the following
sparse-attention kernel is fast.

The target model's sparse path and the draft model's dense attention must not
be confused. They may share parts of the cache infrastructure while needing
different configuration objects and kernel contracts.

![Score context blocks with the indexer, select candidates, then read the selected main KV blocks.](assets/sparse-attention.gif)

## 8. Unified execution, graph replay, and request state

The [unified-path contract][unified] makes eager and graph decode share metadata
preparation and padding semantics. Its `refresh_decode_metadata` contract avoids
independently evolving eager/replay logic for each backend.

| Execution fact | What to preserve |
| --- | --- |
| Captured capacity exceeds live requests | Inactive rows do not read invalid pages or emit results. |
| Persistent buffer addresses are reused | Refresh values in place under the expected graph contract. |
| Request IDs or pool slots are reused | A new admission must not inherit old RNG/stop/speculation state. |
| A request is retracted/restored | Preserve the supported state, then rebind what needs rebinding. |

Read [slot-state tests][slottests] when adding state indexed by request slot.
Some state is exported/restored, some is constant, and some is reconstructed
from accepted token history. Declare the category rather than relying on
accidental persistence.

![Graph replay submits a saved execution structure using refreshed inputs; the GPU still computes the answer.](assets/graph-replay.gif)

### Memory release is an execution feature

The memory-saver contract requires managed persistent allocations to participate
in release/resume. A tiny ordinary allocator tensor retained by a new feature
can pin memory and break the promised release behavior. Test repeated cycles
and any lazy allocations, not just the first startup.

## 9. DSpark and other speculative execution

Read the [DSpark drafter][drafter] and [MiniMax draft model][draftmodel]. The
draft proposes work, the target verifies it, and accepted output advances the
request. Draft and target can have different layer counts, attention layouts,
quantization, and graph eligibility.

In the inspected MiniMax draft module, the checkpoint's confidence head is not
loaded and the full block is verified each step. That is a revision-specific
implementation detail, not a rule for all DSpark models or future revisions.

Track proposed, verified, accepted, and emitted token counts independently.
Define whether “acceptance length” includes the bonus token. Do not compare
real acceptance with a forced/simulated acceptance number as if both establish
the same model quality or execution behavior.

```text
useful output per second = committed output tokens / total serving time
```

Draft throughput by itself does not answer that question. Extra verification,
KV state, and synchronization can outweigh saved target rounds.

![A greedy toy example keeps a valid draft prefix, discards the rejected suffix, and commits a target correction.](assets/speculative-decoding.gif)

This illustrates the commit boundary, not DSpark's exact draft/verification algorithm.

## 10. What “speed of light” execution tries to reduce

Here it is a performance target: get close to the time required by unavoidable
compute and data movement. It does not mean every model uses one universal
fastest kernel.

| Technique | Potential benefit | Check before claiming it is engaged |
| --- | --- | --- |
| Native control and overlap | Smaller exposed host gaps | Timeline of the control and forward threads. |
| Graph replay | Less repeated launch/setup overhead | Eligible graph route for actual batch shapes. |
| Fused projections/prologue | Fewer intermediates and launches | Chosen model and attention-prologue implementation. |
| Fused communication/norm | Less movement and synchronization | Selected distributed kernel and topology. |
| Quantized GEMM/MoE | Less weight traffic and efficient matrix operations | Runtime formats and concrete provider. |
| Sparse attention | Less selected-history attention work | Indexer plus attention cost at the real context length. |
| Monokernel | Fewer decoder-layer launch boundaries | Explicit model/hardware-specific implementation and dispatch. |

The [monokernel design][monokernel] describes one persistent launch for a
decoder layer, with tasks communicating through tagged mailboxes. It is
**not one launch for the entire model**, and not automatically active for
MiniMax on AMD. Ordinary graphs, fusion, and optimized kernels can operate
without that model-specific monokernel.

```text
ideal stage time ≥ max(required arithmetic / attainable compute rate,
                      required memory traffic / attainable bandwidth)
```

This roofline-style bound is approximate. Real stages also have dependencies,
communication, launch costs, occupancy limits, and imperfect overlap. Use
achievable rates for the dtype/layout, not an unrelated peak specification.

## 11. Locate a bottleneck without guessing

| Observation | Next source/measurement |
| --- | --- |
| Gateway waits while engine is healthy | Frontend transport, queues, request arrival/credit rules. |
| Few active requests with many waiting | Scheduler chunk admission, available groups/slots, head-of-line work. |
| Long prefill becomes progressively slower | Indexer/attention shape scaling and cache transfer costs. |
| Short decode has large gaps | Control/forward timeline, graph eligibility, synchronization. |
| One rank spends much longer in a collective | Earlier per-rank compute and routing imbalance. |
| Cache restore dominates | Host copy size, effective bandwidth, fences, and admission policy. |
| Kernel microbenchmark wins but serving does not | Whether it is selected, stage fraction, and changed shapes. |

The GPU-issuing thread matters for profiling. Capturing only the control thread
can produce CPU events with no useful GPU kernel attribution. Read the
profiling/thread section of the [event-loop design][eventdoc] before selecting
the capture scope. Confirm a tiny trace actually contains GPU kernels before
spending a long serving run on profiling.

Kernel sums across ranks/streams are not elapsed time. Keep prefill, decode,
draft, verification, and transfers distinguishable in the analysis.

## 12. Code-reading and exercise route

| Order | Read | Exercise |
| --- | --- | --- |
| 1 | [Serve orchestrator][serve] | Draw gateway, rank processes, and sockets. |
| 2 | [Rust event loop][loop] | Follow one plan and its completion feedback. |
| 3 | [C++ scheduler][scheduler] | Explain admission versus capacity recovery. |
| 4 | [Cache coordinator][coordinator] | Separate prefix identity from physical placement. |
| 5 | [HostDataPlane][host] → [DeviceHandle][device] | Find where CPU coordination becomes GPU work. |
| 6 | [Model executor][executor] | Identify metadata refresh and graph selection. |
| 7 | [MiniMax][minimax] → [MSA][msa] | Follow indexer, cache writes, and attention. |
| 8 | [Kernel selection][selection] | Prove which implementation is selected for one shape. |

Useful read-only searches inside the inspected checkout:

```bash
rg -n 'pub fn round' tokenspeed-engine/crates/ts-control/src/event_loop.rs
rg -n 'class HostDataPlane' python/tokenspeed/runtime/engine/rust_host.py
rg -n 'def execute_forward_op' python/tokenspeed/runtime/execution/model_executor.py
rg -n 'class KernelPlan|def select_kernel' tokenspeed-kernel/python/tokenspeed_kernel/selection.py
rg -n 'class MiniMax|class Minimax' python/tokenspeed/runtime/models/minimax_m3.py
```

For model launch commands, use the repository's recipe builder and the
[existing reproduction record](minimax-amd-bringup.md). Keep launch recipes in
the project's established recipe system when contributing model support.

## 13. Three bounded coding labs

**A. Scheduler ownership.** Extend a relevant test under
[scheduler Python tests][schedtests]. Exercise admission, an in-flight abort,
and resource reuse. Assert observable state/progress rather than method-call
counts. Explain why a late result cannot corrupt the next request.

**B. Kernel selection.** Pick an existing operation family. Read its contract,
provider registration, compatibility filters, and correctness test. Add a real
missing shape or dtype case. Verify selected dispatch and numerical agreement;
do not silently catch a provider error and use a slower substitute.

**C. One original optimization.** Start with a measured hotspot and source
review. Explain its work partition or memory traffic. Build a candidate and
test small, large, irregular, and relevant TP shapes. Check existing PRs for
duplication before proposing it. Measure the final path in serving, including
quality and release/resume behavior when the change touches persistent state.

For forward/kernel iteration, follow the repository's reload-forward workflow
where supported; validate the final change from a fresh server. Reloading is
not a substitute for validating startup, capture, or changed weight layout.

## 14. Boundaries to remember when adapting vLLM ideas

| Useful idea to adapt | What must be translated into TS's structure |
| --- | --- |
| A faster attention/indexer algorithm | Kernel-family contract, metadata, cache recipe, dtype/layout. |
| Fused projection or collective | Existing model/layer interface and selected provider. |
| Better prefix reuse | Logical prefix/coordinator ownership, not a model-private dictionary. |
| New quantization support | Weight loading, optional kernel dependency, registry, numerical tests. |
| Better scheduling policy | Shared native scheduling path and supported role semantics. |

Preserve the existing architecture instead of copying a framework's control
flow wholesale. A good adaptation keeps the mathematical idea while honoring
the destination framework's ownership and execution contracts.

Recall questions: Who owns GPU work? Why are prefix granularity and kernel page
size different? What survives retraction? What proves a fast provider is used?
Why might a monokernel be irrelevant to the current MiniMax path? If you can
answer those with source references, you understand the most important TS
boundaries well enough to begin focused changes.

## Pinned source links

[revision]: https://github.com/ajith-sirra-amd/tokenspeed/commit/e0ab02c1377533a2daf5a322f19139163c57fd3e
[serve]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/cli/serve_smg.py
[entry]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/entrypoints/engine.py
[eventdoc]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/docs/design/event-loop.md
[loop]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-engine/crates/ts-control/src/event_loop.rs
[host]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/engine/rust_host.py
[device]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/execution/device.py
[executor]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/execution/model_executor.py
[scheddoc]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/docs/design/scheduler.md
[scheduler]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-scheduler/csrc/scheduler/scheduler.cpp
[cachedoc]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/docs/design/cache-concepts.md
[prefix]: https://github.com/ajith-sirra-amd/tokenspeed/tree/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-scheduler/csrc/cache/prefix
[allocator]: https://github.com/ajith-sirra-amd/tokenspeed/tree/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-scheduler/csrc/cache/allocator
[coordinator]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-scheduler/csrc/cache/coordinator/cache_coordinator.h
[registry]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-kernel/python/tokenspeed_kernel/registry.py
[selection]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-kernel/python/tokenspeed_kernel/selection.py
[minimax]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/models/minimax_m3.py
[loader]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/model_loader/loader.py
[msa]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/layers/attention/backends/paged/msa.py
[msakernels]: https://github.com/ajith-sirra-amd/tokenspeed/tree/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa
[unified]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/docs/design/unified_path.md
[slottests]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/test/runtime/test_slot_state.py
[drafter]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/execution/drafter/dspark.py
[draftmodel]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/python/tokenspeed/runtime/models/minimax_m3_dspark.py
[monokernel]: https://github.com/ajith-sirra-amd/tokenspeed/blob/e0ab02c1377533a2daf5a322f19139163c57fd3e/docs/design/monokernel.md
[schedtests]: https://github.com/ajith-sirra-amd/tokenspeed/tree/e0ab02c1377533a2daf5a322f19139163c57fd3e/tokenspeed-scheduler/python/tests
