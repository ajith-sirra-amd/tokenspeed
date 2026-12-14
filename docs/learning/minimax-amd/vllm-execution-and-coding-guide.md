# vLLM: from a request to the code you can change

**The goal is to follow one request through vLLM, explain why each component
exists, and make a small, testable change in the correct component.** Read this
in layers. Understanding the scheduler does not require first mastering every
attention kernel.

Companions: [model fundamentals](minimax-amd-execution-guide.md),
[TokenSpeed execution](tokenspeed-execution-and-coding-guide.md),
[SGLang execution](sglang-execution-and-coding-guide.md), and the
[MiniMax implementation comparison](minimax-vllm-vs-tokenspeed.md).

Read each concept in three steps: **picture → explanation → source link**.
The diagrams use short labels and automatically sized boxes. Open a diagram
at full size if your Markdown viewer scales it down. Arrows show dependencies
or data movement unless a figure explicitly says it is a timeline. All small
numbers below are teaching examples, not measured MiniMax performance.

## Reading map and source version

| Pass | Read | What you should be able to do afterward |
| --- | --- | --- |
| First | Sections 1–5 | Draw the request path and explain batching. |
| Second | Sections 6–10 | Explain memory, model execution, kernels, and graphs. |
| Third | Sections 11–14 | Diagnose distributed, speculative, and serving behavior. |
| Coding | Sections 15–18 | Navigate real source, design a fix, and validate it. |

This guide was checked on December 11, 2026 against upstream vLLM commit
[`8a36f080e2a28a91137d86ef503eab6e37d0a9d4`][revision]. Source links are
pinned to that revision. It is a source reference, **not a claim that the SA
MiniMax container contains exactly this code**. The
[reproduction record](minimax-amd-bringup.md) identifies the separate SA image.
Flags, defaults, and source locations change; inspect your installed revision.
In this revision, the GPU runner is `v1/worker/gpu/model_runner.py`.

**Your learning route**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 A["Request<br/>path"] --> B["Memory<br/>and math"]
 B --> C["Performance<br/>evidence"]
 C --> D["One tested<br/>change"]
```

Treat this like learning a kitchen: follow an order first, then study each workstation.

## 1. The mental model: a restaurant with shared workstations

An API server takes orders. A scheduler decides which orders advance next.
The model runner lays out the ingredients. GPU kernels perform the calculations.
The KV cache holds useful preparation from earlier work. The output processor
sends the answer back a little at a time.

| Component | Its job | A useful boundary |
| --- | --- | --- |
| API/frontend | Validate, render chat, tokenize, stream responses | A chat message is not yet a GPU tensor. |
| Engine core | Coordinate scheduled work and results | Coordination is different from model mathematics. |
| Scheduler | Choose requests and token work within budgets | It does not multiply weight matrices. |
| Cache manager | Own allocation, reuse, and release of KV blocks | A block ID is metadata, not the tensor contents. |
| Executor/worker | Carry work to the participating devices | TP ranks must execute compatible work. |
| Model runner | Prepare tensors/metadata and invoke the model | It translates a scheduling decision into device work. |
| Model/layers/backends | Implement the architecture and operations | Kernel choice depends on shape, dtype, hardware, and configuration. |
| Output processor | Convert results into client-visible output | GPU completion and client receipt are different times. |

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 28, "nodeSpacing": 40, "rankSpacing": 50}, "themeVariables": {"fontSize": "18px"}}}%%
flowchart TD
    A["HTTP request"] --> B["Validate and tokenize"]
    B --> C["AsyncLLM<br/>and engine client"]
    C --> D["EngineCore"]
    D --> E["Scheduler<br/>and KV manager"]
    E --> F["Executor<br/>and GPU workers"]
    F --> G["GPU model runner"]
    G --> H["Model layers<br/>and kernels"]
    H --> I["Sample or<br/>verify tokens"]
    I --> J["Update request<br/>and cache state"]
    J --> E
    J --> K["Detokenize and stream"]
    K --> L["Client"]
```

Arrows show ownership and dependencies. They do not imply one Python function,
one operating-system process, or one GPU launch per box.

## 2. The small amount of math you need repeatedly

Let `B` be the number of requests in a batch, `T` the number of token rows
processed in a forward, `S` the cached context length, `H` the hidden width,
`Hq` the number of query heads, `Hkv` the number of KV heads, and `D` the head
dimension. These are different quantities.

| Operation | Simplified shape or equation | Meaning |
| --- | --- | --- |
| Projection | `[T, H] × [H, N] → [T, N]` | Turn each token representation into another representation. |
| Q/K/V | `Q=[T,Hq,D]`, `K,V=[T,Hkv,D]` | Questions, lookup keys, and values to retrieve. |
| Attention | `softmax(QKᵀ / sqrt(D) + mask) V` | Weight earlier information according to relevance. |
| Residual | `new = old + update` | Add a revision instead of replacing the whole draft. |
| Gated FFN | `down(activation(gate(x)) × up(x))` | Build a richer per-token representation. |
| Sampling | `logits → probabilities → token ID` | Choose a next token under the request's rules. |

These are mathematical shapes. Packed tensors, fused QKV, transposed weights,
quantization scales, and TP sharding change the physical layout.

**Projection: the same rows, new features**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 X["Token rows X<br/>T = 6, H = 4"] --> M["Multiply by W<br/>4 by 3"]
 M --> Y["Result Y<br/>6 rows, 3 features"]
```

`[6,4] × [4,3] → [6,3]`. The inner size must match. The six token rows survive; each row
gets three new features.

**Attention: a question searches earlier notes**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 Q["Q: current questions"] --> S["Q times K transpose<br/>Relevance scores"]
 K["K: lookup keys"] --> S
 S --> M["Scale and mask<br/>Hide invalid or future positions"]
 M --> P["Softmax<br/>Weights sum to one"]
 P --> R["Weighted sum of V"]
 V["V: stored information"] --> R
 R --> O["Context for each query"]
```

For one query, attention weights `[0.75, 0.25]` and scalar values `[4, 8]` give `0.75×4
+ 0.25×8 = 5`. Real values are vectors. With grouped-query attention, several query
heads share a KV head.

**FFN and residual: calculate a revision, then add it**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 X["Token vector x"] --> G["Gate projection<br/>then activation"]
 X --> U["Up projection"]
 G --> P["Multiply element by element"]
 U --> P
 P --> D["Down projection"]
 D --> A["Add update to x"]
 X --> A
 A --> Y["Revised token vector"]
```

The gate controls each intermediate feature; it does not choose experts. A residual is
ordinary addition: `[2,3] + [0.1,-0.2] = [2.1,2.8]`. This sketches one FFN sublayer;
normalization and scaling follow the model.

**Prefill:** process prompt positions. Independent token rows within a layer
can be processed together, with a causal attention mask.
**Decode:** process newly generated positions using previous KV.
Ordinary autoregressive decode usually contributes one new input row per live
request; speculation can contribute several verification rows.

For a 100-token prompt, the last prompt position's logits can produce the first
output token. The next decode forward consumes that emitted token to produce
the following one. Do not assume that every returned token implies a separate
full-prompt forward.

**Prefill and decode: read the prompt, then extend it**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 P["Prompt: 100 tokens"] --> F["Prefill 100 positions<br/>Save their K and V"]
 F --> L["Last prompt logits"]
 L --> A["Emit output token A"]
 A --> D["Decode input A<br/>Read history; append KV"]
 D --> B["Emit output token B"]
 B --> E["Decode input B<br/>Continue the same way"]
```

`B` counts requests; `T` counts rows processed this round. Three ordinary decoding
requests often give `T=3`; one 100-token prompt gives `T=100`. Speculative verification
can add multiple rows per request.

## 3. Startup: what happens before the first request

Read the [CLI][cli], [server setup][api], [worker][worker], and [runner][runner].

1. Parse CLI/configuration and identify the platform and distributed layout.
2. Load model configuration and tokenizer; resolve the model class.
3. Start the engine and workers required by the executor.
4. Initialize devices, communication groups, and model modules.
5. Load, shard, and where required transform weights into runtime layouts.
6. Determine cache requirements and memory capacity; allocate KV storage.
7. Prepare/compile eligible execution paths and capture graph shapes.
8. Complete readiness checks and accept work.

**Startup: prepare the kitchen before taking orders**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Parse config and choose platform"] --> B["Create engine and workers"]
 B --> C["Initialize devices and collectives"]
 C --> D["Read and transform weights"]
 D --> E["Plan and allocate cache"]
 E --> F["Compile and capture eligible shapes"]
 F --> G["Model readiness"]
 G --> H["Serve requests"]
```

A progress log tells you which preparation stage is active. Downloading or repacking
weights is different work from compiling a kernel.

The exact ordering has device- and executor-specific details. A health endpoint
responding at the HTTP layer does not by itself prove the model has completed
startup; use the serving stack's readiness contract.

**Why startup may be slow:** downloading weights, disk reads, deserialization,
repacking, JIT compilation, autotuning, communication initialization, and graph
capture are separate costs. Find the last progressing stage before changing a
timeout. A warning followed by a fallback is not automatically the cause of a
later failure.

**Configuration families:** model/tokenizer, load format, dtype/quantization,
parallelism, scheduler, cache, compilation, speculation, and observability.
Follow a flag into its config object, then into its consumer. Parsing a flag is
not proof that the intended kernel uses it.

**A flag needs a complete route to the GPU**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 A["CLI flag"] --> B["Config field"]
 B --> C["Consumer<br/>and dispatch"]
 C --> D["Observed kernel"]
```

Follow all four boxes. A correctly parsed flag can still be irrelevant to the selected model path.

## 4. One request, from HTTP to engine input

Start at [chat serving][chat] or [completion serving][completion]. Chat requests
need a chat template: roles and messages become a tokenizable prompt with the
model's required special tokens. A wrong template can hurt accuracy even when
every GPU operation is correct.

The frontend validates lengths, sampling settings, response format, and model
selection. It prepares text or multimodal inputs and calls the engine client.
[AsyncLLM][async] manages asynchronous request submission and result delivery;
the [input processor][input] prepares engine-compatible inputs. The
[engine client][client] crosses the engine-process boundary when configured.

```mermaid
%%{init: {"sequence": {"width": 150, "height": 76, "actorMargin": 38, "messageMargin": 48, "boxMargin": 16, "wrap": true, "wrapPadding": 20, "actorFontSize": 18, "messageFontSize": 17}}}%%
sequenceDiagram
    participant U as Client
    participant A as API and<br/>AsyncLLM
    participant E as EngineCore
    participant W as GPU workers
    U->>A: Messages and<br/>sampling settings
    A->>E: Prepared request
    loop Until finished or aborted
        E->>W: Scheduled token work
        W-->>E: Model and<br/>sampling results
        E-->>A: Committed output tokens
        A-->>U: Streamed text chunks
    end
    E->>E: Release request-owned<br/>resources
```

**Trace these fields:** request ID, prompt token IDs, computed-token count,
output IDs, sampling parameters, assigned KV blocks, and finish reason.
Keep token IDs distinct from decoded text. One token may produce no independently
printable text yet, and one network chunk may contain several tokens.

Cancellation needs a complete route back into the engine. Closing the HTTP
connection must not leave an indefinitely generating request holding KV pages.

**Cancellation: close the order and return its rooms**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Client cancels"] --> B["Frontend sends abort"]
 B --> C["Engine marks request aborted"]
 C --> D["Stop scheduling new work"]
 D --> E["Handle outstanding work safely"]
 E --> F["Release request references"]
 F --> G["Return eligible blocks to pool"]
```

A late worker result must not revive the request. A shared cache block remains protected
while another request still owns a reference.

## 5. Engine iteration and the scheduler

Open [EngineCore.step][core], then [Scheduler.schedule][scheduler]. The useful
simplified loop is:

```text
plan = scheduler.schedule()
result = executor.execute_model(plan)
result = sample_if_execution_returns_no_sampled_result(result)
process_aborts_that_arrived_during_execution()
outputs = scheduler.update_from_output(plan, result)
deliver(outputs)
```

This is explanatory pseudocode. The source also has asynchronous/batch-queue
paths, grammar handling, distributed coordination, and other responsibilities.

**One serving round has a feedback loop**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Schedule token work"] --> B["Execute on workers"]
 B --> C["Sample or verify"]
 C --> D["Handle aborts and commit progress"]
 D --> E["Deliver output"]
 D --> A
```

The plan reserves work; returned results establish what really advanced. Do not treat
proposed speculative tokens as committed output.

### Scheduling is token accounting

The inspected V1 scheduler describes work using how many tokens a request has
computed versus how many it needs, including speculative candidates. It is
not simply two completely separate queues called “prefill” and “decode.”

| Limit | Controls | Does not guarantee |
| --- | --- | --- |
| `max_num_seqs` | Scheduler sequence capacity | That this many requests will fit in KV memory or run simultaneously. |
| `max_num_batched_tokens` | Token work allowed in an iteration, subject to other constraints | Maximum request context length. |
| `max_model_len` | Supported total sequence/context bound | Enough memory for that length at every concurrency. |
| KV memory capacity | Resident cached state | A particular latency or throughput. |
| Client concurrency | Outstanding requests offered by the client | The server's active batch size. |

For example, C64 with sequence capacity 48 can leave requests waiting. Raising
capacity alone may do little when KV space, token budget, or long-prefill
admission remains the real limit.

**Concurrency passes through several gates**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Client offers 64 requests"] --> B{"Sequence slots?"}
 B -->|Available| C{"Token work budget?"}
 C -->|Available| D{"KV capacity and other constraints?"}
 D -->|Satisfied| E["Run selected work"]
 B -->|Full| W["Wait or retry admission"]
 C -->|Exhausted| W
 D -->|Not satisfied| W
```

With a 48-sequence limit, 64 offered requests cannot all occupy those slots at once.
More slots do not create additional KV memory or token budget.

### A tiny batch example

Assume two requests each need one decode row, and a third needs 100 uncached
prompt rows. With a six-row work budget, a possible iteration is:

```text
request A: 1 decode row
request B: 1 decode row
request C: 4 prompt rows
total:     6 rows
```

The actual policy decides the ordering. Packed execution may concatenate these
rows rather than constructing a dense `[3, 100, H]` tensor full of padding.
Request offsets, positions, and block tables let attention distinguish them.

**Pack useful rows instead of padding whole requests**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["A: one decode row"] --> P["Packed rows<br/>A0 | B0 | C0 C1 C2 C3"]
 B["B: one decode row"] --> P
 C["C: four prompt rows"] --> P
 P --> O["Request offsets: 0, 1, 2, 6"]
 O --> N["C still has 96 prompt rows<br/>to schedule in later rounds"]
```

`1 + 1 + 4 = 6` rows exhaust this example budget. The offsets separate requests even
though their rows share one packed tensor.

**Chunked prefill** splits a long prompt across rounds. Smaller chunks can
reduce interference with decode; larger chunks may improve GEMM efficiency.
The best size depends on the workload. “Smaller always wins” is false.

**Chunk size changes the tradeoff**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 P["Same long prompt"] --> S["Smaller chunks<br/>More scheduling turns"]
 P --> L["Larger chunks<br/>More work per turn"]
 S --> A["Potentially less decode interference"]
 L --> B["Potentially better GEMM efficiency"]
```

The arrows describe possible benefits, not guarantees. Compare time to first token and
decode latency as well as total throughput.

### Invariants worth protecting in a scheduler patch

- Token allocations stay within the applicable iteration budgets.
- KV ownership remains valid until all users of those blocks finish.
- A waiting or preempted request eventually has a path to progress.
- Computed, proposed, accepted, and emitted tokens remain distinct.
- An aborted request cannot reappear through a late worker result.
- Distributed participants agree on work that needs collectives.

**Token state is a ledger**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 S["Scheduled or reserved"] --> C["Computed"]
 C --> V["Verified when speculative"]
 V --> K["Committed"]
 K --> E["Emitted to client"]
 S -.-> A["Abort or rejection<br/>Release unused reservations"]
 V -.-> A
```

These counts can differ. The scheduler must keep both its budget ledger and its
block-ownership ledger consistent.

## 6. KV cache: storage, reuse, and pressure

Read the [cache manager][kvmanager], [block pool][blockpool], and
[cache utilities][kvutils]. Think of a hotel: a request gets a list of room
numbers, not one giant contiguous apartment. Physical cache blocks can be
allocated and reused without reserving the maximum sequence length up front.

If a block holds 16 token positions and a request needs 35 positions, a simple
full-attention example needs `ceil(35 / 16) = 3` blocks. Its logical blocks
could map to physical block IDs `[7, 2, 11]`. The block table supplies that map.

**Paged storage and fast attention are different ideas.** Paging solves layout
and allocation problems. Flash-style attention improves how attention computes
and moves data, often without materializing the entire score matrix. A backend
can combine both.

**Paged KV: room numbers, not one giant apartment**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 L["Logical blocks<br/>0 | 1 | 2"] --> T["Block table<br/>7 | 2 | 11"]
 T --> P["Physical storage<br/>7: tokens 0–15<br/>2: tokens 16–31<br/>11: tokens 32–34"]
```

`ceil(35/16)=3` blocks. The last block has 13 unused token slots in this simple example.
Paging locates data; an attention kernel decides how to read and calculate with it.

### Memory math you can do on paper

For an ordinary full-attention model, before sharding and extra metadata:

```text
KV bytes per token = 2 × layers × KV heads × head dimension × bytes per element
```

The `2` is for K and V. With 32 layers, 8 KV heads, dimension 128, and BF16:
`2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KiB/token`.
An 8192-token sequence needs about **1 GiB** of KV in this example.

**Build the memory bill one factor at a time**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["K and V<br/>2 tensors"] --> B["32 layers × 8 KV heads"]
 B --> C["128 values per head<br/>2 bytes per BF16 value"]
 C --> D["128 KiB per token"]
 D --> E["8192 cached tokens"]
 E --> F["1 GiB of KV payload"]
```

Each arrow adds another multiplier. This example excludes weights, workspaces, metadata,
scales, and allocator overhead.

This formula is a teaching model, not MiniMax's complete memory budget.
Sparse index caches, MLA, sliding windows, recurrent states, scale tensors,
alignment, replicated heads, speculative reservations, and distributed cache
layouts require their actual cache specifications. TP does not automatically
divide every allocation by the number of GPUs.

### Prefix caching

Identical compatible token prefixes may reuse already computed KV blocks.
The block identity includes prefix context and applicable extra identity,
such as adapter or multimodal information; matching text alone is insufficient.
Reuse normally occurs at supported block boundaries, with implementation-specific
handling of tails and the final position needed for logits.

Imagine two requests sharing 7000 of 8192 prompt tokens. That is about 85.4%
**potential token reuse**. Actual hits depend on residency, block boundaries,
eviction, compatible identities, and the cache layer being measured.

**Prefix reuse: share the common preparation**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 P["Compatible shared prefix<br/>7000 logical tokens"] --> A["Request A<br/>1192-token suffix"]
 P --> B["Request B<br/>Different 1192-token suffix"]
 P --> C["Resident reusable blocks"]
 C --> R["Reuse cached KV"]
 A --> N["Compute uncached positions"]
 B --> N
```

`7000/8192 ≈ 85.4%` is potential overlap. Real reuse can be lower because the prefix
must match cache identity, supported block boundaries, and residency.

Three measurements must remain distinct:

| Measurement | What it answers |
| --- | --- |
| Dataset/trace overlap | How much input could theoretically be reused? |
| Server prefix-cache hit metric | How much reuse did this cache observe under its metric definition? |
| Client input tokens/s | How many logical input tokens were served per second, including reused input? |

A cache hit avoids recomputing old KV. **Decode still reads relevant old KV** to
answer a new query. Cached input therefore is not equivalent to zero-cost input.

**A cache hit saves a write-producing calculation, not every read**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 H["Prefix hit"] --> S["Skip rebuilding old K and V"]
 Q["New decode query"] --> R["Read relevant cached K and V"]
 S --> R
 R --> O["Calculate attention output"]
```

Like keeping notes from yesterday: you avoid rewriting them, but still need to consult
them. Logical input TPS can include reused tokens; it is not a count of newly computed
prompt rows.

### Pressure, preemption, and offload

When admission fails, the scheduler may postpone or preempt work according to
its configured policy. Recomputing evicted state costs time. Host/off-device
cache introduces copy bandwidth, ownership, and completion-fence costs.
See [KV transfer interfaces][kvtransfer] for connector-based transfers.
Automatic prefix caching, CPU offload, and disaggregated KV transfer are
different mechanisms; do not infer one from another's flag.

**When GPU cache space runs short**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 R["Need more KV space"] --> F{"Enough free blocks?"}
 F -->|Yes| A["Allocate and proceed"]
 F -->|No| P["Apply configured policy"]
 P --> W["Wait or preempt"]
 P --> E["Evict reusable state<br/>Recompute if needed later"]
 P --> O["Transfer state<br/>Only with a supported path"]
 O --> C["Wait for transfer completion<br/>before using restored state"]
```

GPU hits, host-cache restores, and recomputation have different costs. Offload and
prefill/decode transfer also require explicit ownership; an API flag alone does not
establish that contract.

## 7. From a schedule to actual tensors

The [executor][executor] coordinates workers. A [worker][worker] owns its device
and invokes the [GPU model runner][runner]. The runner translates request-level
state into model-level inputs and attention metadata.

Typical data includes:

| Data | Why it exists |
| --- | --- |
| Packed input token IDs | Embedding lookup for this round's rows. |
| Position IDs | Positional encoding at each request's true position. |
| Request-to-row offsets | Identify where each request's rows start/end. |
| Sequence lengths | Bound valid history and mask padded positions. |
| Block tables | Locate each request's cached history. |
| Slot mapping | Locate destinations for new K/V writes. |
| Sampling metadata | Temperature, penalties, constraints, RNG, selected rows. |
| Distributed metadata | Shard sizes, padding, and collective participation. |

A runner bug can give a perfectly implemented attention kernel the wrong
position or page. When output is wrong, first distinguish **wrong inputs to the
kernel** from **wrong arithmetic inside the kernel**.

**The runner turns a work order into addressed data**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 S["Schedule and request state"] --> R["GPU model runner"]
 R --> I["IDs, positions<br/>and request offsets"]
 R --> M["Lengths, block tables<br/>and write slots"]
 I --> F["Model forward"]
 M --> F
 F --> O["Selected hidden rows"]
 O --> P["Sampling metadata<br/>and output handling"]
```

A block table is the address book for old KV; a slot mapping is the destination list for
new KV. Correct arithmetic cannot repair the wrong address book.

## 8. Inside a decoder block

Begin with [Llama's implementation][llama] because its dense path is easier to
read than a sparse MoE model. Then follow [linear layers][linear], attention,
normalization, activation, and the model's weight loader.

```text
token IDs → embeddings
repeat for each decoder layer:
    normalize
    project Q, K, V
    apply positional transform such as RoPE
    write current KV and attend to valid history
    output projection and residual update
    normalize
    dense FFN or routed MoE
    residual update
final normalization → vocabulary logits → sampling
```

Ordering and fusion are model-specific. Some architectures use Q/K norms,
shared experts, special residual scaling, different activations, or recurrent
blocks. Preserve the actual model equations; do not transplant a dense recipe
into MiniMax without checking its configuration and implementation.

**One decoder layer: two updates and two skip paths**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 X["Hidden state x"] --> N["Normalize"]
 N --> Q["QKV projections<br/>and positional transform"]
 Q --> A["Write KV; attend to history"]
 A --> P["Output projection"]
 P --> R["Add attention update"]
 X --> R
 R --> N2["Normalize"]
 N2 --> F["Dense FFN or MoE"]
 F --> R2["Add FFN update"]
 R --> R2
 R2 --> Y["Next layer<br/>or final norm and logits"]
```

This is a conventional pre-norm teaching sketch. Follow your model for exact
normalization, residual scaling, fusion, and cache behavior.

### Linear layers and tensor parallelism

Column-parallel projection splits output features. Row-parallel projection
splits the reduction/input dimension and combines contributions. This is why
a seemingly local projection can require an all-reduce or reduce-scatter.
Weight-loading code must shard the checkpoint consistently with the forward.

**Column split concatenates features; row split sums contributions**

**Column-parallel example**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 X["Same x"] --> W0["Output columns 0–3"]
 X --> W1["Output columns 4–7"]
 W0 --> Y0["Local y0"]
 W1 --> Y1["Local y1"]
```

**Row-parallel example**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Input slice x0 × weight rows 0"] --> S["Sum partial outputs"]
 B["Input slice x1 × weight rows 1"] --> S
 S --> Y["Combined output y"]
```

Column-parallel outputs can stay sharded for the next operation; gathering is not always
needed. A row-parallel reduction may produce a full or sharded result according to the
collective and layout.

### MoE: selected specialists

A router scores experts, selects a small group per token, sends/organizes token
rows for those experts, runs their FFNs, and combines weighted outputs.
Shared experts may run alongside routed experts. See [FusedMoE][moe].

Only selected experts perform token computation, but the full set of required
weights must still be stored across the deployment. Tiny per-expert batches,
routing imbalance, and communication can dominate even when active parameter
count looks small.

**MoE: route one token to selected specialists**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 X["Token representation"] --> R["Router scores experts"]
 R --> K["Select top-k experts"]
 K --> A["Expert 2 FFN"]
 K --> B["Expert 7 FFN"]
 A --> C["Weighted combination"]
 B --> C
 C --> Y["Token update"]
```

For an illustrative top-2 route, `update = w2×expert2(x) + w7×expert7(x)`. IDs and
weights are examples. Many tokens choosing one expert can leave other experts underused.

### MiniMax-specific reading

Follow the [model registry][registry] into [MiniMax's model package][minimax].
The inspected revision includes platform-specific implementations. Our older
SA image is a separate artifact; verify its installed modules before assuming
these source files are its live execution path.

For MiniMax sparse attention, separate the indexer's candidate selection from
the attention calculation over selected blocks. Sparse attention does not
mean the indexer, KV storage, or all long-context work is free.

**Sparse attention has a selection stage and a reading stage**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 Q["Current query"] --> I["Indexer evaluates candidates"]
 H["Cached index information"] --> I
 I --> B["Selected block IDs"]
 B --> A["Attention over selected KV"]
 K["Main KV cache"] --> A
 A --> O["Attention output"]
```

The index cache helps decide where to look. The main KV cache supplies the information
used by attention. They have separate formats, storage costs, and kernel paths.

## 9. Kernel selection and AMD execution

The route is usually **model operation → layer/quantization implementation →
backend/provider → GPU kernel or library**. The attention [selector][selector]
and [ROCm platform][rocm] are useful entry points. Model-specific code may have
additional routes.

**Follow the dispatch ladder**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 M["Model operation"] --> L["Layer and quantization method"]
 L --> C["Capability checks<br/>Shape, dtype, hardware, flags"]
 C --> B["Backend or provider"]
 B --> K["Concrete GPU kernel"]
 K --> T["Confirm in the GPU trace"]
```

Package installation is only availability. Dispatch and the trace establish what ran.

| Decision | Evidence to inspect |
| --- | --- |
| Model class | Loaded architecture/config and registry resolution. |
| Attention backend | Selected backend log and its capability checks. |
| Linear/MoE implementation | Quantization method, dtype, tensor shape, dispatch rules. |
| Concrete kernel | GPU trace or targeted dispatch instrumentation. |
| Graph execution | Capture/replay path and eligible batch shapes. |

An installed AITER package does not prove a forward uses AITER. Neither does
an FP4 checkpoint prove FP4 device compute: loading can transform weights to a
different layout or dtype. Record **checkpoint format, runtime weight format,
activation format, accumulation format, KV format, and index-cache format**
separately.

**Precision is a set of contracts**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 C["Checkpoint codes and scales"] --> L["Weight loader<br/>Shard and transform"]
 L --> W["Runtime weight format"]
 X["Activation format"] --> K["Kernel and accumulation format"]
 W --> K
 K --> Y["Output format"]
 Y -.-> V["Main KV format<br/>and index-cache format"]
```

The dotted arrow means cache-writing operations have additional format contracts. A
label such as FP4 cannot describe all these boxes. For example, FP4 weights can be
consumed with a different activation or accumulation precision.

On AMD, PyTorch still exposes many APIs through `torch.cuda`. ROCm executes
them through the AMD stack. CUDA-named graph code can therefore be used with
HIP graphs, subject to the implementation's support. A CUDA-only extension,
however, does not become portable just because that Python namespace exists.

**The Python namespace is not the hardware backend**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 P["PyTorch torch.cuda API"] --> R["ROCm build and HIP runtime"]
 R --> A["Supported AMD kernels<br/>and libraries"]
 A --> G["AMD GPU"]
```

A kernel or extension still needs an AMD implementation. A CUDA spelling in Python does
not itself imply NVIDIA execution.

Kernel work needs tests for valid shapes, tails, strides, scales, padding,
supported architectures, and graph use. Include both correctness and a
representative performance range; one fast shape is not a general improvement.

## 10. Compilation, graph replay, and overlap

These techniques address different costs:

| Technique | What it saves | What remains |
| --- | --- | --- |
| Operator fusion | Launches and intermediate memory traffic | The required mathematical result. |
| Compilation | Python/operator overhead and optimization opportunities | Unsupported or dynamically handled portions. |
| CUDA/HIP graph replay | Repeated host launch/setup overhead | GPU arithmetic and memory traffic. |
| CPU/GPU overlap | Exposed host preparation time | Dependency boundaries and final synchronization. |
| Communication overlap | Exposed collective time when dependencies permit | Actual bytes and fabric limits. |

Graph replay generally requires stable addresses and a compatible execution
shape. A smaller live batch can use a padded captured shape. Padded rows must
not write another request's cache, affect routing, or emit tokens.

Changing a host-side branch does not automatically change work already captured
in a graph. Validate eager and graph execution, multiple live batch sizes,
and a newly started server. See the [compilation package][compile] and
[runner graph utilities][graphs].

**Timing reminder:** CPU launch duration measures submission, not necessarily
GPU completion. Use GPU events or a device trace for kernels. Synchronize only
at deliberate measurement boundaries; synchronization inside every serving
iteration changes the system being measured.

**Fusion, compilation, and replay remove different work**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 S["Python and operator program"] --> C["Compilation<br/>Lower eligible work"]
 C --> F["Fusion where supported<br/>Combine operations and temporaries"]
 F --> G["Capture eligible launch sequence"]
 G --> R["Replay launches"]
 R --> K["GPU still performs math<br/>and memory operations"]
```

Fusion and graph capture are independent techniques that can compose; not every compiled
region fuses or captures. Replay is a saved launch plan, not a saved answer.

**Graph padding: four places set, three diners**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 L["Live rows: A, B, C"] --> G["Captured capacity: 4 rows"]
 G --> R["A | B | C | inactive"]
 R --> O["Only valid rows may update<br/>request state or emit tokens"]
```

The extra row is capacity, not another request. Safe padding also covers KV writes and
routing, not only the final output.

**Overlap hides work only when dependencies allow it**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 S["Submit GPU work for round n"] --> G["GPU executes round n"]
 S --> C["CPU prepares eligible next work"]
 G --> J["Wait at the true dependency"]
 C --> J
 J --> N["Next dependent GPU work"]
```

Toy timing: 2 ms of CPU preparation plus 8 ms of GPU work is 10 ms if serial, and can
approach 8 ms if fully overlapped. Collectives need the same dependency analysis. These
are illustrative lower bounds, not measured times.

## 11. Parallelism without mixing the terms

| Type | What is divided | Main cost or caveat |
| --- | --- | --- |
| TP | Tensor operations/weights across ranks | Frequent collectives; small batches may underuse shards. |
| PP | Layers across stages | Pipeline bubbles and inter-stage transfers. |
| DP | Requests across model replicas | Load balancing and replica weight memory. |
| EP | Experts across devices | Token dispatch/combine and expert imbalance. |
| Context-related parallelism | Context/query/KV work according to implementation | Attention communication and cache layout constraints. |
| Prefill/decode disaggregation | Serving stages across worker groups | KV handoff, routing, and capacity coordination. |

TP4 versus TP8 is not just dividing the same TPS by four or eight. Local GEMM
shapes, head sharding/replication, collectives, cache capacity, and supported
kernel routes can all change. Measure both total throughput and throughput
per allocated GPU under the same client and quality requirements.

**Parallelism: first ask what is being split**

**TP: one layer's tensor work**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 TX["One operation"] --> T0["Shard on GPU 0"]
 TX --> T1["Shard on GPU 1"]
 T0 --> TY["Required collective or sharded result"]
 T1 --> TY
```

**PP: the layer stack**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 P0["Early layers"] --> P1["Later layers"]
```

**DP: independent requests**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 D0["Request A"] --> D1["Model replica 0"]
 D2["Request B"] --> D3["Model replica 1"]
```

TP shares a calculation, PP hands activations between layer stages, and DP gives
separate requests to replicas. Each replica can itself use TP or PP.

**Experts, context, and serving stages split different things**

**EP: expert ownership**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 ER["Routed tokens"] --> E0["Expert group 0"]
 ER --> E1["Expert group 1"]
 E0 --> EC["Combine token outputs"]
 E1 --> EC
```

**Context parallelism: one attention task**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 C0["Context or query partition 0"] --> CC["Required exchange or reduction"]
 C1["Context or query partition 1"] --> CC
```

**Prefill/decode disaggregation**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 S0["Prefill worker group"] -->|KV handoff| S1["Decode worker group"]
```

Context parallelism has several layouts; inspect the selected implementation. A KV
handoff is a serving-stage transfer, not the same operation as splitting a matrix.

## 12. Sampling, constraints, and speculative decoding

After the selected hidden states are projected into vocabulary logits,
[sampling][sampling] applies the request's rules. Temperature, top-k/top-p,
penalties, allowed tokens, and grammar constraints affect this stage. Greedy
selection is the appropriate argmax path; stochastic sampling also needs
well-defined RNG handling.

The output pipeline must honor EOS, stop strings, token limits, cancellation,
and logprob alignment. String stops can cross token boundaries.

**Sampling chooses a token; output handling decides what to send**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 H["Selected hidden rows"] --> L["Vocabulary logits"]
 L --> R["Apply supported request rules<br/>Masks, penalties, temperature"]
 R --> S["Greedy argmax or stochastic sample"]
 S --> T["Token ID and requested logprobs"]
 T --> O["Detokenize and check stopping"]
 O --> C["Stream valid text<br/>or finish request"]
```

This groups responsibilities, not a mandated ordering of all logits processors. A token
ID is not a network packet; stop strings may span several IDs.

**Speculation analogy:** an assistant drafts several words; the main model checks
them together. See the [speculation package][spec]. The target accepts a valid
prefix, rejects or corrects the rest according to the algorithm, and updates KV
and output state only for the appropriate committed positions.

```text
speedup ≈ accepted output tokens per round × ordinary one-token round time
          / (draft time + verify time + extra coordination)
```

Higher acceptance helps, but drafting and verification can outweigh it.
Acceptance statistics also differ in whether they count a bonus token. Real
acceptance and simulated acceptance are different experiments. A throughput
comparison must disclose that distinction.

For stochastic decoding, distribution preservation requires the algorithm's
correct acceptance/correction procedure; simply keeping matching token IDs
is not a general replacement. New speculative code must handle rejection,
cache rollback/frontiers, EOS inside a proposed block, and padded rows.

**Speculation: commit only the verified prefix**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 D["Draft proposes A, B, C"] --> V["Target verifies proposal"]
 V --> A["Illustration: accept A and B"]
 V --> R["Reject C<br/>Choose correction by algorithm"]
 A --> K["Commit accepted output<br/>and valid cache frontier"]
 R --> K
 K --> N["Continue drafting"]
```

If a round commits 3 output tokens and costs 4 ms, versus 2 ms per ordinary token, its
illustrative gain is `3×2/4 = 1.5×`. Count bonus/correction tokens consistently;
simulated acceptance cannot establish real model quality.

## 13. Features around the core loop

| Feature | Where to begin reading | What a change must preserve |
| --- | --- | --- |
| Multimodal | Input processor, model processor, encoder integration | Feature/token alignment, positions, budgets, and cache identity. |
| LoRA | Adapter management and LoRA-aware runner/layers | Adapter identity, compatible batching, and cache isolation. |
| Structured output | Grammar setup and sampling masks | Valid choices at each accepted token and correct async readiness. |
| Embedding/pooling | Pooling entrypoints and model output handling | Task-specific outputs; generation assumptions may not apply. |
| Tool/reasoning output | OpenAI serving plus parser plugins | Protocol and streaming correctness. |
| KV connectors | Scheduler and worker connector boundaries | Ownership, transfer completion, and failure handling. |
| Hybrid/recurrent models | Cache specs and per-model backends | State lifetime and alignment beyond ordinary K/V pages. |

This is a navigation map, not a guarantee that every combination works for
every model, backend, and hardware generation.

**Features attach to specific boundaries**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 U["Request inputs"] --> I["Input processing"]
 MM["Multimodal features<br/>and token alignment"] --> I
 I --> M["Model execution"]
 L["LoRA adapter identity"] --> M
 H["Hybrid or recurrent state"] --> M
 M --> C["Cache ownership"]
 C <--> K["KV connector transfers"]
 M --> O["Output task"]
 O --> G["Generation and grammar masks"]
 O --> P["Embedding or pooling result"]
 G --> T["Tool or reasoning parser<br/>and streaming protocol"]
```

Adapter and multimodal identity can also affect cache keys. This maps responsibilities;
it does not assert that all combinations or this exact ordering are supported.

## 14. Diagnose performance from the outside inward

First divide latency into stages:

```text
TTFT ≈ frontend + queue + uncached prefill + first-token/output delivery
E2E  ≈ TTFT + time to deliver the remaining output
request TPOT ≈ (E2E - TTFT) / (output_tokens - 1), when output_tokens > 1
```

Streaming buffering and the benchmark's definitions matter. Percentile TTFT,
percentile TPOT, and percentile output length cannot be combined into a valid
percentile E2E estimate by simple multiplication.

**A request has several clocks**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Arrival"] --> B["Frontend and queue"]
 B --> C["Uncached prefill<br/>and first-token work"]
 C --> D["First token received"]
 D --> E["Remaining output arrives"]
 E --> F["Last token received"]
```

TTFT spans arrival to first receipt. E2E spans arrival to last receipt. If E2E is 210
ms, TTFT is 30 ms, and output has 10 tokens, request TPOT is `(210−30)/9 = 20 ms`;
individual gaps can differ.

| Symptom | Investigate first | Useful evidence |
| --- | --- | --- |
| Slow startup | Loading, compile, capture, readiness | Timestamped startup stages, file I/O, worker errors. |
| High TTFT, good decode | Queue/admission, prefix miss, prefill | Waiting count, scheduled prompt rows, actual cache hits. |
| Poor low-C decode | Launch gaps, weight bandwidth, collectives | CPU/GPU timeline and per-layer kernel shapes. |
| Poor high-C throughput | KV pressure, MoE balance, GEMM efficiency | Active batch sizes, preemption, routing/communication. |
| Long pauses | Host cache I/O, synchronization, compilation | Copy streams, host trace, recurring warning timestamps. |
| OOM/exit 137 | Device or host memory; external termination | Device errors, host/container state, OOM events. Exit code alone is insufficient. |
| Accuracy regression | Template, weights/scales, positions, masks | Small reference cases, logits, full task evaluation. |

GPU utilization near 100% means the device is busy. It does not prove the
right kernel is selected or that execution is efficient.

**Choose evidence that matches the symptom**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 S["Slow request or low TPS"] --> T{"Where is the time?"}
 T --> A["Before readiness<br/>Loading, compile, capture"]
 T --> B["Before first token<br/>Queue, reuse, prefill"]
 T --> C["Between output tokens<br/>Decode, copies, communication"]
 A --> E["Timestamped logs and trace"]
 B --> E
 C --> E
 E --> H["One specific hypothesis"]
```

For wrong answers, inspect inputs, layouts, scales, and masks before tuning speed. For
OOM or exit 137, inspect device and host/container evidence rather than diagnosing from
the code alone.

### Read a profile correctly

1. Warm up representative shapes before the capture window.
2. Label prefill, decode/verify, draft, and cache-transfer work.
3. Capture GPU kernels as well as CPU ranges and synchronization.
4. Aggregate by kernel **and** shape/stage; inspect the timeline.
5. Map the dominant kernels back to the actual dispatch path.
6. Change one hypothesis and run correctness before paired A/B performance.

Kernel time summed over ranks or overlapping streams is not wall-clock time.
A long collective may be waiting for a slow peer. Optimizing its arithmetic
may miss the cause. Amdahl's reminder: accelerating a fraction `f` by `s` gives
an ideal whole-run speedup `1 / ((1-f) + f/s)`. Halving a kernel that occupies
10% of elapsed time gives only about 5.3% overall, even before other costs.

**A profile is a map back to source**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 W["Warm representative shapes"] --> C["Capture CPU and GPU timeline"]
 C --> S["Separate prefill, decode,<br/>draft, and transfer"]
 S --> K["Rank kernels by stage and shape"]
 K --> D["Find actual dispatch and source"]
 D --> H["Test one optimization hypothesis"]
 H --> V["Correctness, then matched timing"]
```

Two 5 ms kernels that overlap fully occupy a 5 ms wall-clock interval, not 10 ms. A
collective can look slow because its peer arrives late.

**Amdahl: shrinking one slice does not shrink the whole pie equally**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 A["Before: 100 ms<br/>Other: 90<br/>Hotspot: 10"] --> B["Make hotspot<br/>2 times faster"]
 B --> C["After: 95 ms<br/>Other: 90<br/>Hotspot: 5"]
 C --> D["Whole-run speedup<br/>100 / 95 = 1.053"]
```

For a 2× end-to-end target, first identify enough elapsed time to remove. A kernel-only
gain must be followed by a serving measurement.

### Make a fair benchmark record

Record model/tokenizer revision, image/source, device count, TP/EP/DP, precision,
cache types, speculation, server flags, input/output distribution, concurrency,
prefix reuse, warmup, timed window, drain policy, errors, and quality score.
Report output TPS, input TPS, per-GPU TPS, TTFT, TPOT/ITL, E2E, and percentiles.

Start with `vllm bench serve --help` for the installed client. A fixed-length
test isolates execution changes; a multi-turn agentic replay includes arrival
timing, history growth, branching, and cache lifecycle. Equal average lengths
alone do not make those workloads equivalent.

**A fair comparison keeps the experiment under control**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 W["Same workload and quality requirement"] --> A["Baseline server"]
 W --> B["Candidate server<br/>Declared change"]
 A --> M["Same warmup, timed window,<br/>drain and error accounting"]
 B --> M
 M --> R["Compare TPS and latency<br/>Record cache and acceptance"]
```

Fixed lengths are like a controlled kitchen drill. Agentic replay is a service with
returning customers and growing orders. Measure both for different questions; record all
configuration differences.

## 15. Your source-reading route

Follow this order with an editor. At each stop, write down the input, output,
owner, and one invariant before going deeper.

| Stop | File and symbols | Question to answer |
| --- | --- | --- |
| 1 | [Chat serving][chat] | How does a message become an engine request? |
| 2 | [AsyncLLM][async]: `generate`, `add_request` | How are input and output lifetimes connected? |
| 3 | [EngineCore][core]: `add_request`, `step` | Where does a serving iteration begin/end? |
| 4 | [Scheduler][scheduler]: `schedule`, `update_from_output` | Which tokens are planned versus committed? |
| 5 | [KVCacheManager][kvmanager]: `allocate_slots` | Why can this request be admitted now? |
| 6 | [Executor][executor] and [worker][worker] | How does the plan reach all ranks? |
| 7 | [GPUModelRunner][runner]: `execute_model`, `sample_tokens` | Which tensors and backend metadata are constructed? |
| 8 | [Llama][llama]: model, decoder layer, attention, MLP | What are the equations and shard boundaries? |
| 9 | [Attention selector][selector], [linear][linear], [MoE][moe] | Why is this implementation selected? |
| 10 | [Output processor][output] | How do token IDs become a finished client response? |

Useful read-only commands inside a checkout:

```bash
git rev-parse HEAD
rg -n 'def schedule|def update_from_output' vllm/v1/core/sched/scheduler.py
rg -n 'def execute_model|def sample_tokens' vllm/v1/worker/gpu/model_runner.py
rg -n 'class Llama|def forward|def load_weights' vllm/model_executor/models/llama.py
rg -n 'get_attn_backend|quant_method' vllm/v1 vllm/model_executor
```

Use an isolated checkout for coding. Follow its environment and contribution
instructions, including the matching ROCm installation path on AMD. A local
editable Python install does not rebuild changed native kernels by itself.
These guides were validated as documentation; the exercises below have not
been run as new GPU experiments.

**Read down to a kernel and trace results back up**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Chat serving and AsyncLLM"] --> B["EngineCore and scheduler"]
 B --> C["KV manager and executor"]
 C --> D["Worker and model runner"]
 D --> E["Model, layers, backend, kernel"]
 E --> F["Output processor and stream"]
```

At each stop record four things: **input, output, owner, invariant**. This makes the
source table above an investigation route rather than a list of filenames.

## 16. Four coding labs, in increasing difficulty

### Lab A: understand and test a scheduler boundary

Read [existing scheduler tests][schedtests] and their fixtures. Pick a behavior
such as a chunked prompt competing with an existing decode request. First run
the nearest existing test, then add a behavior case using its real scheduler.

```bash
.venv/bin/python -m pytest tests/v1/core/test_scheduler.py --collect-only -q
.venv/bin/python -m pytest tests/v1/core/test_scheduler.py -q
```

These commands require the repository's configured test environment; do not
assume all imports are GPU-independent. A good assertion checks scheduled
token work, progress, and ownership under the relevant budgets. A weak assertion
only checks that a method was called.

**Completion criterion:** predict each iteration on paper, then explain why
the real result matches or why your mental model was incomplete.

**Lab A: predict the schedule before running it**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart LR
 I["Scheduler fixture<br/>Prompt + decode"] --> P["Predict next round"]
 P --> R["Run behavior<br/>test"]
 R --> C["Compare budget,<br/>progress, ownership"]
```

A failing prediction is useful: locate the rule you missed, then make the assertion
express the actual contract.

### Lab B: follow prefix reuse and eviction

Use [prefix-cache tests][prefixtests]. Construct two prompts with an identical
prefix and different suffixes. Exercise a block boundary, then forced pressure.
Check reused blocks, suffix computation, and correct release after completion
or cancellation. Include an incompatible identity case when touching hashing.

**Completion criterion:** explain why a resident compatible block can be reused,
why an evicted or incompatible one cannot, and who releases the last reference.

**Lab B: test the lifecycle, not only a cache hit**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["Request A creates prefix blocks"] --> B["Compatible B reuses them"]
 B --> C["Finish or cancel A"]
 C --> D["B still protects shared blocks"]
 D --> E["Release B; apply eviction pressure"]
 E --> F["Later request may need recomputation"]
 A --> G["Incompatible identity<br/>Must not reuse those blocks"]
```

Include a partial block and the final reference release. Memory correctness must survive
both successful completion and cancellation.

### Lab C: trace a model projection

Start with one Llama attention projection. Identify the checkpoint tensor,
weight-loader transformation, local TP shape, quantization method, and concrete
GEMM implementation. Validate against a small reference before optimizing.

Then repeat the same exercise for MiniMax's index projection or expert FFN.
This exposes why copying a kernel name from another framework is insufficient:
input layouts, scale conventions, padding, and output contracts must agree.

**Completion criterion:** draw every tensor's logical and local shape and show
numerical agreement for supported shapes, including a non-tile-aligned case.

**Lab C: follow one tensor through every representation**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 W["Checkpoint tensor"] --> L["Load and TP-shard"]
 L --> P["Pack weights and scales"]
 P --> K["Selected projection kernel"]
 X["Known small input"] --> K
 K --> Y["Actual output"]
 X --> R["Independent mathematical reference"]
 W -->|Logical weights| R
 Y --> C["Compare values and shapes"]
 R --> C
```

Use the same logical weights in both paths. A packed byte layout is not itself the
mathematical matrix.

### Lab D: make one measured performance change

Pick a hotspot demonstrated by the baseline. Form a concrete hypothesis, for
example: “too few independent programs are launched for this long-context
indexing shape.” Change partitioning or fusion only after identifying the
required reduction, numerical tolerance, and memory ownership.

Validate kernel correctness, actual dispatch, eager/graph behavior, TP4/TP8
where relevant, model quality, and repeated matched end-to-end benchmarks.
Place kernel performance experiments under the repository's benchmark area;
extend existing correctness suites for regression coverage.

**Completion criterion:** another engineer can reproduce the gain and explain
the correctness boundary using your evidence, without relying on your intuition.

**Lab D: close the evidence loop**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 B["Measured baseline hotspot"] --> H["Specific source-level hypothesis"]
 H --> P["Small patch"]
 P --> C["Correctness and dispatch checks"]
 C --> A["Repeated matched A/B runs"]
 A --> D{"Useful end-to-end gain?"}
 D -->|Yes| R["Document tradeoffs and propose patch"]
 D -->|No| L["Record finding; revise hypothesis"]
 L --> H
```

Keep negative results. They prevent repeating a kernel experiment that looks promising
in isolation but slows the actual workload.

## 17. A six-stage path to independent vLLM work

| Stage | Deliverable | You are ready to advance when… |
| --- | --- | --- |
| 1. Request flow | One-page request/process drawing | You can locate every box in source. |
| 2. Scheduling | Three hand-worked batch timelines | You can explain waiting, chunking, and preemption. |
| 3. Memory | A KV budget and reuse example | You can distinguish logical tokens from physical blocks. |
| 4. Forward execution | Shapes and kernel route for one layer | You can follow loader → layer → backend → kernel. |
| 5. Measurement | Reproducible baseline plus short trace | You can separate queue, compute, transfer, and launch costs. |
| 6. Contribution | One focused fix with tests and evidence | You can defend every changed line and its failure cases. |

Use a small supported model for learning mechanics, then reproduce the relevant
case on MiniMax. Large-model startup should not be the inner loop for a frontend
or CPU scheduler experiment. A small model does not substitute for final
MiniMax validation when a change affects its path.

**Six stages, one concrete artifact at each stage**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 A["1. Draw the request path"] --> B["2. Predict batch timelines"]
 B --> C["3. Calculate a KV budget"]
 C --> D["4. Trace shapes and dispatch"]
 D --> E["5. Explain a measured trace"]
 E --> F["6. Submit a focused, tested change"]
```

Advance when you can explain your artifact without copying the guide. Use small cases
for understanding and representative cases for final validation.

## 18. Recall questions and contribution habits

Try answering without looking, then revisit the linked section:

1. Why can C64 have only 20 requests executing? Several independent admission
   limits exist; concurrency is offered load, not a guarantee of residency.
2. Does prefix caching remove decode attention? No; decode still reads history.
3. Does a 2× kernel gain imply 2× serving TPS? No; use stage time and Amdahl's law.
4. Can graph padding affect correctness? Yes, if inactive rows write or commit.
5. Why test cancellation? Resources and late results outlive the HTTP call.
6. Why inspect weight loading? Runtime layout can differ from checkpoint layout.
7. Why can TP8 be slower at C1? More communication and smaller local work.
8. What proves an optimization is active? The resolved execution path and trace,
   followed by a controlled end-to-end measurement.

Before proposing a public change, read the checked-out repository's current
contribution rules, search for duplicate work, and discuss architectural changes
with maintainers. Learn from existing implementations without importing a large
unrelated redesign. A useful PR explains the failing behavior, the invariant
restored, the tests, and any measured performance or quality tradeoff.

**Recall the ownership chain before proposing a change**

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "padding": 24, "nodeSpacing": 30, "rankSpacing": 38}, "themeVariables": {"fontSize": "17px"}}}%%
flowchart TD
 R["Request identity and lifetime"] --> S["Scheduling and budgets"]
 S --> M["Memory and valid rows"]
 M --> K["Math and selected kernels"]
 K --> O["Committed output and cleanup"]
 O --> E["Quality and performance evidence"]
 E --> P["Focused contribution<br/>with maintainer-aligned scope"]
```

Use the eight recall questions as a self-check against these boxes. A good contribution
explains both the improvement and the boundary it must preserve.

## Pinned source links

[revision]: https://github.com/vllm-project/vllm/commit/8a36f080e2a28a91137d86ef503eab6e37d0a9d4
[cli]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/entrypoints/cli/serve.py
[api]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/entrypoints/openai/api_server.py
[chat]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/entrypoints/openai/chat_completion/serving.py
[completion]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/entrypoints/openai/completion/serving.py
[async]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/engine/async_llm.py
[input]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/engine/input_processor.py
[client]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/engine/core_client.py
[core]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/engine/core.py
[scheduler]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/core/sched/scheduler.py
[kvmanager]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/core/kv_cache_manager.py
[blockpool]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/core/block_pool.py
[kvutils]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/core/kv_cache_utils.py
[kvtransfer]: https://github.com/vllm-project/vllm/tree/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/distributed/kv_transfer
[executor]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/executor/multiproc_executor.py
[worker]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/worker/gpu_worker.py
[runner]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/worker/gpu/model_runner.py
[llama]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/model_executor/models/llama.py
[linear]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/model_executor/layers/linear.py
[moe]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/model_executor/layers/fused_moe/layer.py
[registry]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/model_executor/models/registry.py
[minimax]: https://github.com/vllm-project/vllm/tree/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/models/minimax_m3
[selector]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/attention/selector.py
[rocm]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/platforms/rocm.py
[compile]: https://github.com/vllm-project/vllm/tree/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/compilation
[graphs]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/worker/gpu/cudagraph_utils.py
[sampling]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/worker/gpu/sample/sampler.py
[spec]: https://github.com/vllm-project/vllm/tree/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/worker/gpu/spec_decode
[output]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/vllm/v1/engine/output_processor.py
[schedtests]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/tests/v1/core/test_scheduler.py
[prefixtests]: https://github.com/vllm-project/vllm/blob/8a36f080e2a28a91137d86ef503eab6e37d0a9d4/tests/v1/core/test_prefix_caching.py
