# MiniMax-M3.1-Flash: vLLM versus TokenSpeed, end to end

Source and execution study, audited December 7, 2026. This comparison explains
the implementation and recorded runs; it does not announce a new measured speedup.

Read the [execution guide](minimax-amd-execution-guide.md)
first for the vocabulary. Use this file for the detailed comparison, and the
[bring-up record](minimax-amd-bringup.md) for commands,
source revisions and validation evidence. These are the three
maintained learning documents.

## 1. What is being compared?

**TS already engages useful optimized execution paths.** Native scheduling,
graph replay, MXFP8 GEMMs, fused projections, sparse attention, prefix caching
and eligible fused collectives are present. The biggest differences from the
SA image are its specialized FP4 expert chain, compressed attention/index KV,
additional producer/consumer fusions, long-prefill parallelism, CPU prefix
offload and DSpark.

| Reference | Exact scope |
| --- | --- |
| SA vLLM | [Run 45233004275, attempt 1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45233004275/attempts/1), single-instance TP4 C64 row. Image `vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1@sha256:f8e8ab239e5edb7c3070c5802fc7fc0cbb889513bf81183dfc98ce1c77e1dfe1`. Source extracted from that image, including its custom `amd_kernels` package. |
| TS source | Audited fork commit `8cfed308eef2b7b738581156b32760a70c677221`, upstream base `0e7c82af5597d2687417cdde36f6da68c3441355`. Runtime/kernel changes correspond to the two focused support PRs applied together. |
| Fresh TS execution | [MI350X TP8 run 47753581538](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47753581538): 64 kernel/model tests, 3 chat-answer checks, 8 serving checks; prefill and decode graphs. This is correctness evidence. |
| TS performance | Earlier MI355X TP4 full-graph [run 47148718646](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47148718646). Different workload and earlier upstream base; keep that distinction when quoting throughput. |

This is **the optimized SA image versus our selected TS configuration**, not a
claim about every vLLM deployment or the latest upstream vLLM. The extracted overlay does not
contain every generic frontend/scheduler file; those portions below explain
the architecture, while kernel-specific claims come from the image source.

Evidence has four levels: **source** means a route exists; **selected** means
arguments and dispatch conditions choose it; **observed** means logs or tests
confirm execution; **measured gain** requires a controlled before/after run.
We do not have a new valid GPU kernel-duration profile from this audit, so the
optimization priorities below are investigation priorities, not a ranked
top-ten kernel report.

## 2. Model facts that determine the paths

The [pinned canonical config][config] has 60 layers, hidden width 6144, 64 query
heads, 4 KV heads and head dimension 128. RoPE rotates 64 dimensions with
theta 10,000,000. It uses Gemma-style RMSNorm and per-head Q/K normalization.

All 60 entries of this checkpoint's sparse-attention frequency are enabled.
The first three layers have dense feed-forward networks; the remaining 57
have 128 routed experts, top-4 routing, and one shared expert. **Dense FFN does
not mean dense attention.** The runtime can support other attention layouts,
but that does not change this pinned checkpoint's layout.

MiniMax's expert activation is generalized SwiGLU: alpha 1.702, clamp 7,
and the up branch uses `up + 1`. Routing uses sigmoid scores, correction bias
for selection, normalized selected weights and routed scaling factor 2.
An optimization must preserve these details; substituting ordinary SwiGLU or
softmax routing changes the model.

| Per-rank geometry | TP4 | TP8 | Why it matters |
| --- | ---: | ---: | --- |
| Query heads | 16 | 8 | Attention kernel shape changes. |
| KV heads | 1 | 1, replicated | Four global KV heads cannot be divided into eight distinct heads. |
| Index-query heads | 1 | 1, replicated | Index heads must follow the fused projection's head mapping. |
| Routed expert intermediate width | 768 | 384 | An optimized TP4 expert kernel is not automatically a TP8 kernel. |

TP8 distributes weights further, but does not halve each rank's attention KV
relative to TP4. Communication and smaller GEMMs can offset the extra compute.

## 3. One request, from arrival to retirement

```mermaid
flowchart TD
    A[Load weights and select kernels] --> B[Allocate caches, warm up and capture graphs]
    B --> C[HTTP request, chat template and tokenization]
    C --> D[Queue, prefix lookup and cache admission]
    D --> E[Prefill uncached prompt chunks]
    E --> F[Final norm, vocabulary projection and first token]
    F --> G[Decode through the target model]
    G --> H{Speculation enabled?}
    H -->|SA DSpark| I[Draft candidates, target verification and acceptance]
    H -->|Current TS| J[One target step and greedy selection]
    I --> K[Commit emitted tokens and stream response]
    J --> K
    K --> L{EOS, stop, limit or cancellation?}
    L -->|Continue| G
    L -->|Finish| M[Retire request and retain reusable prefix blocks]
```

The diagram groups the recurring operations; it is not the precise launch
ordering of the speculative pipeline. Accepted tokens, not every draft or
verification row, count toward useful output throughput.

| Stage | SA vLLM reference | Our TS path | Practical implication |
| --- | --- | --- | --- |
| Load | AMD Quark MXFP4 checkpoint, custom expert/dense kernel preparation; draft model also loaded. | Canonical MXFP8/NVFP4 checkpoint; AMD provider converts routed expert weights to MXFP8 once and shuffles weights/scales. | Weight format and execution precision differ before the first request. Conversion is a startup cost, not repeated on every token. |
| Frontend | vLLM OpenAI server, 8 renderer workers, explicit MiniMax reasoning/tool parsers. | `ts serve` launches the SMG Rust gateway, rendering/tokenization and direct ZMQ engine connection. | Frontend architecture differs; neither architecture alone proves lower latency. |
| Tokenization | Chat-template processing and prompt validation. | Gateway L0/L1 tokenizer caches enabled by default in the audited launcher. | Tokenizer-cache hits are not GPU KV-cache hits. |
| Scheduling | V1 engine/V2 model runner selected by SA; continuous request scheduling and chunked work. | Rust host control loop, C++ scheduler and Python GPU-forward thread. In-flight depth 1 in this aggregate PP1 configuration. | TS can plan CPU work while GPU work runs; depth 1 does not imply simultaneous independent GPU forwards. |
| Prefix lookup | GPU cache plus eager CPU offload with LRU eviction. | GPU prefix caching; `--disable-kvstore`. | Repeated agentic context can benefit substantially from a larger host tier. |
| Prefill | Up to 32768 batched tokens; custom sparse kernels and eligible TP4 sequence-parallel prefill from 4096 tokens. | 512-token chunks, 512-token prefill graphs, sparse Triton attention. | The TS baseline favors bounded chunks. Long-prefill behavior needs separate tuning. |
| Decode | Compressed sparse attention, native MXFP4 routed experts, eligible fusions and DSpark verification. | BF16 KV, MXFP8 AITER routed experts, sparse Triton decode, graph replay. | Different arithmetic, cache traffic and number of useful tokens per target pass. |
| Output selection | Custom sampling/top-p routes and batch-sharded DSpark sampling. | Selected `sampling_backend='greedy'`: argmax and token distribution across ranks. | Greedy validation does not validate probabilistic sampling parity. |
| Response | MiniMax reasoning/tool parser flags enabled. | Text and streaming checks passed; observed content retains `<mm:think>` and has null `reasoning_content`. | Ordinary answers work; MiniMax tool/reasoning API parity is not established. |
| Retirement | Engine retires requests and manages reusable GPU/CPU prefix blocks. | Scheduler owns request/cache lifetime; disconnect recovery and later generation passed. | A clean response is only one part of serving correctness. |

For TS thread ownership read the [event-loop design][event-loop], the
[CLI/gateway launcher][serve], and the [cache design][cache-design]. The cached
SMG source in the investigation is older than the currently pinned gateway;
the claim here is that MiniMax parser parity was not configured/validated,
not that no gateway version can support it.

## 4. Inside each target-model layer

Before the first decoder layer, token IDs pass through the embedding table.
After all 60 layers, a final normalization and vocabulary projection produce
logits over 200064 tokens; the canonical model does not tie the embedding and
output weights. Both stacks retain this model-level structure. Prefill only
needs output logits for the requested positions; decode and speculative
verification have different row counts. This is why a draft/verification row
count must not be equated with user concurrency.

### 4.1 Normalization, residuals and communication

Both stacks have fused normalization and communication. TS's
[communication manager][comm] can defer an FFN reduction until the next
layer's input norm and fuse all-reduce, residual addition and normalization.
Gemma norm uses the correct `1 + weight` convention. Iris initialization was
observed on all eight ranks of the fresh validation. Eligibility still depends
on layout, row count, numerical mode and configuration; initialization alone
does not prove every layer used a fused collective.

SA's [AMD norm integration][vnorm] logs TP4 all-reduce + add + Gemma RMSNorm.
It also supports producer quantization and deferred feed-forward reduction
for eligible paths. Some fusions are disabled inside DBO microbatches.

**Adaptation:** inspect the actual norm-to-GEMM boundaries for extra reads,
writes or quantization. TS already has the basic all-reduce/norm fusion, so
reimplementing it without a measured gap would duplicate existing capability.

### 4.2 QKV, index projections, normalization and cache insertion

TS's [MiniMax model][model] combines `[Q, K, V, index-Q, index-K]` into one
projection. The indexer fuses its normalization and RoPE. The attention
prologue owns main Q/K normalization, RoPE and cache writes. Dense projections
use registry-selected MXFP8 GEMMs; the exact implementation varies with shape.

SA's [attention integration][vattn] can combine QKV GEMM, norm, RoPE and
NVFP4 main/index cache insertion in one eligible path. It also has an
attention-output-to-MXFP8 path feeding the output projection, avoiding an
intermediate BF16-to-FP8 conversion for eligible decode shapes. That path has
shape and graph-mode restrictions; its presence is not proof that all of SA's
decode batches used it.

**Adaptation:** profile separate quantization/prologue launches and bytes moved.
A fusion should save a real intermediate and preserve partial RoPE, Gemma/QK
norm rounding, KV scales and graph replay. A combined projection already exists
in TS; the opportunity is to extend the fused boundary where measurements justify it.

### 4.3 Sparse index selection and attention

MiniMax's indexer selects **blocks** of historical context. It does not simply
replace the entire context with 16 individual tokens. The audited kernel family
uses head dimension 128, page size 128 and top-16 block selection, with its
causal and mandatory/local-block rules.

| Component | SA image | TS selected path |
| --- | --- | --- |
| Main K/V | NVFP4 compressed pages. | BF16 pages. |
| Index-key cache | NVFP4. | BF16 in the selected portable path. |
| Index decode | Specialized NVFP4 score/top-16; optional four-rank split and chained attention. | Separate index scoring/top-k followed by attention. |
| Prefill | Specialized compressed sparse attention and index kernels. | Portable sparse prefill kernel; already computes attention on selected blocks. |
| Decode reduction | Shape-dependent fused/chained/split implementations. | Split sparse decode plus merge already implemented. |
| FP8 alternative | FP8 used for the draft cache. | Portable MSA signatures support FP8-E4M3 main K/V, with BF16 queries/index cache; not validated in our current serving baseline. |

Read [TS sparse attention][msa-kernel], [TS indexer][indexer], and
[SA sparse-layer kernels][sparse-layer]. SA's split-four indexer requires its
specific four-rank geometry and eligible query/row counts, and is disabled in
DBO contexts where its requirements do not hold. It is not a generic TP8 toggle.

**Adaptation:** first identify whether index scoring, top-k, sparse attention or
the split merge dominates. Investigate a shape-appropriate fused score/top-k or
attention chain. FP8 main KV is a separate precision experiment with a smaller
implementation gap than a new 4-bit cache. NVFP4/MXFP4 would also require cache
allocation, page layout, scale handling, prologue, attention, transfer and
prefix-reuse changes.

Some source supports reusing index selections across layers. The SA command
does not establish that this approximate path was enabled. Do not adopt it as
an exact fusion or attribute SA's published result to it.

### 4.4 Dense feed-forward layers

The first three layers use dense FFNs. Both stacks have MXFP8 dense linear
paths. SA additionally supplies specialized GEMM kernels and eligible
producer-quantization fusions. TS uses its normal dense dispatcher and
generalized activation. Inspect real prefill/decode shapes before selecting a
tile or adding a fused activation/quantization boundary.

### 4.5 Router, routed experts and shared expert

Current TS flow:

```text
normalized BF16 hidden states
  -> FP32 router projection
  -> sigmoid / correction-bias top-4 / normalized route weights
  -> AITER fused MXFP8 routed experts
  -> combine with separately computed MXFP8 shared expert
  -> one TP reduction of the combined output, possibly deferred into norm
```

The router's Hopper-specific fast path is not selected on AMD. See
[MiniMaxM3SparseMoeBlock][model] and [MoEBlock][moe-block]. AITER's fused MoE
already includes expert work and route weighting; it is not a sequence of
ordinary Python matmuls. The remaining shared-output addition is separate.

SA's [expert adapter][vmoe] selects a custom [MXFP4 expert chain][moe-chain]
for the eligible Quark geometry, even though the CLI says `--moe-backend aiter`.
That chain selects different implementations by row count, combines routing
with MXFP4/MXFP8 input quantization where eligible, runs MXFP4 routed experts
and MXFP8 shared experts, and integrates output combination. Shared work can
be folded into a chain or use an auxiliary stream depending on shape/context.
The generic `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0` setting does not disable
every custom shared-expert integration in this image.

The current TS [AMD provider][aiter-provider] states
`supports_deferred_finalize=False`. The runtime's existing deferred
finalize-plus-shared path is NVIDIA-specific. Also, the [TS stream helper][stream]
serializes the branches during HIP graph capture because cross-queue barriers
were expensive. **Removing a guard is not an optimization until it is measured.**

Two practical candidates are an AMD-capable finalize/shared contract and
MiniMax-specific router/quantization fusion. Both must preserve FP32 routing,
biased selection versus unbiased weights, ties, scaling and generalized SwiGLU.

### 4.6 Why native FP4 is a larger change

Canonical NVFP4 storage and Quark MXFP4 execution have different scale/layout
contracts. Our [AITER bridge][aiter-bridge] converts canonical expert weights
through BF16 into MXFP8 once at load and preserves separate gate/up scales.
It does not run native 4-bit expert arithmetic.

The inspected gfx950 A4W4 registration in TS requires standard SwiGLU and
rejects MiniMax's alpha/beta combination. Other TS providers support other
contracts; that does not make this particular kernel a compatible backend
switch. A native FP4 path needs a compatible loader, scale handling, activation,
TP4/TP8 geometry, kernel dispatch, numerical tests and renewed full accuracy.

## 5. Graphs, scheduling, parallelism and cache features

| Feature | SA reference | TS status in our MiniMax runs |
| --- | --- | --- |
| Decode graphs | Captured; breakable graph and V2 runner configuration. | Enabled; substantial older eager-to-graph gain already measured. |
| Prefill graphs | Image has graph machinery; inspect actual eligible routes rather than equating every prefill with a captured graph. | Fresh MI350X TP8 logs both engagement and first replay; earlier MI355X TP4 full-graph run also completed. |
| CPU/GPU overlap | Engine scheduling and runner machinery. | Native control loop plans while the forward thread runs; resolved depth 1. |
| Mixed prefill/decode batches | Scheduler supports combining eligible work; exact behavior depends on runner and limits. | Current resolved `enable_mixed_batch=False`. Passing mixed-length request tests does not mean mixed prefill/decode batching was enabled. |
| DBO | Enabled, decode threshold 32768 and prefill threshold 16384. | No equivalent configuration is selected in this baseline. |
| Sequence-parallel prefill | Custom TP4 path enabled from 4096 tokens; quantized collectives and replicated output-projection weights. | That SA-specific MiniMax path is not engaged. Framework parallelism support is a different claim. |
| Prefix cache | GPU + CPU; overall reported hit 96.864%. | GPU-only selected; 69.995% in the older fixed workload, 98.4375% in a fresh repeated-prompt serving check. These are different tests. |
| CPU/disk KV tiers | SimpleCPUOffloadConnector; 1,349,000,000,000-byte CPU budget, eager stores, CPU LRU. | Framework tier/transfer infrastructure exists, but KV store is disabled in the validated command. |
| TP | Reference TP4. | TP4 and TP8 supported; current refreshed validation is MI350X TP8. |
| EP / attention DP / PP / multinode | Not used by this single-instance reference. | Not validated by this support configuration. New AITER provider explicitly requires EP1. |
| Prefill/decode disaggregation | Other result rows exist; excluded from this comparison. | Not exercised in our aggregate MiniMax validation. |
| Whole-layer monokernel | Code exists, but the actual reference resolves `monokernel=False`. | MiniMax absent from the supported decode-monokernel architecture list; not engaged. |
| Hot reload / memory release | Not measured as a comparison here. | Reload-forward flag enabled; persistent provider weights use the memory-saver ownership contract. Fresh-start serving and clean shutdown observed; do not infer exhaustive lifecycle validation. |

At C64, three drafts plus the target row suggest roughly 256 target verification
rows per full batch, far below SA's 32768 decode-DBO threshold; even 128 resident
requests imply only about 512 such rows. Consequently, `--enable-dbo` alone is
not evidence of a decode gain in this run. It can matter for larger prefill work.

SA's [sequence-parallel prefill][sp-prefill] replicates full output-projection
weights, costing approximately 3.1 GB per rank across this model, and changes
communication. Copying only the 32768-token budget into TS would not reproduce it.

## 6. Drafting, sampling and API features

SA's result schema labels speculation broadly as MTP, but the command chooses
**DSpark**. Its draft has five dense layers and consumes target hidden-state
taps at layers 3, 17, 31, 45 and 59, with a 4096-token sliding window. It is not
simply one extra ordinary MiniMax target layer.

The image includes fused draft embedding/norm/FC, attention/MLP and context-KV
paths, plus batch-sharded draft sampling. See [draft integration][vdraft] and
[speculator][vspec]. The configuration requests three speculative tokens and
**synthetic acceptance length 2.88**. That is neither observed natural acceptance
nor evidence that the synthetic policy preserves the target distribution.
Do not divide 3150 TPS by 2.88 to estimate a target-only run.

TS already contains [MiniMax DSpark model code][tsdraft] and a generic DSpark
execution path. Our selected `speculative_algorithm=None` means it is not used.
AMD draft loading, attention, target taps, verification, rejection, cache
rollback and accuracy remain a separate integration/validation task.

| User-visible capability | What the present evidence establishes |
| --- | --- |
| Text generation / streaming | TS's fresh answer and serving checks passed. |
| MiniMax reasoning fields / tool calls | Explicitly configured in SA. Current TS validation establishes plain content, not parsed MiniMax reasoning/tool parity. |
| Probabilistic temperature/top-p sampling | SA uses probabilistic draft sampling. Current TS benchmark/evaluation is greedy; other sampling paths require their own checks. |
| Grammar / JSON-constrained output / detailed logprobs | Framework facilities are not evidence of this model/backend's validation; no parity claim here. |
| Vision or other multimodal inputs | SA explicitly uses `--language-model-only`. TS served text only, even though its resolved language-model-only flag is false. No multimodal support claim from these runs. |
| Long context up to 1M | Model/SA configuration allows it. Fresh TS serving limit is 10240; this PR evidence does not certify 128K or 1M serving. |
| Long-context retrieval | NIAH remains useful follow-up for cache/position/attention changes; it does not replace full GSM8K. |

## 7. Configuration and throughput differences

Use the [recorded complete SA command][sa-command] and
[fresh TS command argument list][ts-command] for reproduction. Important
environment differences are SA's AITER route enablement, breakable graphs and
V2 runner; TS's `AITER_FLYDSL_FORCE_REDUCE=1` and both runtime guards set to
`error`. Those guards detect late compilation and forbidden data-plane sync.

| Setting | SA TP4 C64 reference | Fresh TS TP8 serving validation |
| --- | --- | --- |
| Model | `amd/MiniMax-M3.1-Flash-Quark-MXFP4` | Canonical `MiniMaxAI/MiniMax-M3.1-Flash` snapshot |
| Expert execution | Custom native MXFP4 | `--moe-backend aiter_mxfp8` |
| Main/index KV | NVFP4 / NVFP4 | BF16 / BF16 |
| TP / max sequences | 4 / 128 | 8 / 64 |
| Model length | 1048576 | 10240 |
| Prefill budget | 32768 batched tokens | 512-token chunks and prefill capture |
| Decode graph maximum | 2048 capture tokens | 64, explicit sizes 1/2/4/8/16/32/64 |
| Prefix tiers | GPU + CPU | GPU |
| Speculation | DSpark, three drafts, synthetic acceptance | Disabled |

The next table uses the **earlier MI355X TP4 benchmark**, not the fresh MI350X
serving test. Matching TP and concurrency still leaves major workload differences.

| Measurement | SA MI355X TP4 C64 | TS MI355X TP4 C64 |
| --- | ---: | ---: |
| Total output tokens/s | 3150.1185 | 1885.2177 |
| Output tokens/s/GPU | 787.5296 | 471.3044 |
| Input tokens/s, including reused tokens | 448575.9280 | 15081.74 |
| Input length | Mean 143806.55 | Fixed 8192 |
| Actual output length | Mean 1009.88 | Fixed 1024 |
| Prefix reuse | 96.864% GPU + CPU | 69.995% GPU |
| Measurement | About 3607.54 s | 300 s submissions, then drain; drain included |

The output ratio is **59.85%**. It is a useful progress reference, not a claim
that TS's engine is exactly 40.15% slower. SA reports 88.896% GPU contribution
and 7.968% CPU contribution to the overall hit rate; its 97.294% theoretical
cache rate is a separate field. Input throughput includes reused prompt tokens
and must not be read as newly computed prefill tokens/s.

Earlier full MI355X GSM8K used all 1319 questions: TP4 strict 96.3609%, flexible
96.2851%; TP8 strict 96.9674%, flexible 96.8916%. Those results precede the
refreshed upstream base. The fresh MI350X run did not rerun full accuracy.

## 8. What to adapt, and in what order

Choose the actual first kernel change from a valid profile. The order below
balances implementation scope and evidence; expected impact is qualitative.

| Investigation | Helps | Work size | Required proof before claiming success |
| --- | --- | --- | --- |
| AMD routed/shared finalization fusion | Decode and prefill; avoids a temporary/addition if the provider exposes the right output | Medium | Correct route accumulation and shared sum; TP4/TP8; replay and release/resume; fewer bytes/launches and lower end-to-end time. Existing provider returns finalized output, so a new contract may be needed. |
| MiniMax router + top-k + quantization | Especially small decode batches; may also help prefill | Medium | Preserve FP32 router semantics, sigmoid+bias selection, unbiased normalized weights and scale 2. Compare against real routing distributions, including ties. |
| Index scoring/top-k and sparse decode specialization | Long context and decode | Medium–large | Exact selected-block semantics and numerical tolerances, short/long contexts, uneven lengths, TP4/TP8, graph bucket transitions. |
| FP8 main KV trial | Cache capacity and long-context bandwidth | Medium validation effort | Prove selected kernels and scale handling, prefix reuse, full GSM8K and retrieval checks. Existing kernel signatures reduce implementation work, not the need for validation. |
| Norm/prologue/output quantization fusion | Decode launch and memory overhead; some prefill | Medium–large | Preserve rounding, partial RoPE and cache writes; demonstrate that removed intermediates appear in the profile. |
| Larger prefill chunks / MiniMax SP prefill | Long prompts and prefill throughput | Medium for tuning; large for SP | Measure TTFT and decode interference, memory cost, collective volume and TP portability. |
| CPU KV tier for agentic replay | Reused long contexts and cache capacity | Medium–large integration | Correct transfer/eviction/cancellation/reuse; record hit-rate denominator, host bandwidth and CPU memory consumption. |
| Native FP4 experts | Expert weight traffic and low-precision compute | Large | Compatible format/activation/geometry, full accuracy and MI355X before/after; no assumption that Quark and canonical layouts interchange. |
| 4-bit main + index KV | Very long-context memory and traffic | Large | End-to-end cache layout, index selection, prologue, attention, transfer and accuracy validation. |
| DSpark with natural acceptance | Useful tokens per target pass | Large | Correct verification/rejection and rollback, natural acceptance distribution, full accuracy and target-only comparison. |

Keep native host scheduling, existing graphs, fused QKV/index projections,
MXFP8 dense GEMMs and eligible Iris/norm fusions engaged while experimenting.
One change at a time makes attribution possible. Do not start with a whole-layer
monokernel before establishing which unfused boundaries actually dominate.

### Related work checked to avoid duplication

On December 7, read both the descriptions and changed-file lists of:

- [TS #4212](https://github.com/lightseekorg/tokenspeed/pull/4212): softmax top-k
  fused with gfx950 A4W4 preparation for Qwen4. Its routing-method opt-in and
  kernel preparation may be useful prerequisites; MiniMax's sigmoid/correction
  bias semantics are different. Do not reproduce its generic mechanism blindly.
- [TS #3805](https://github.com/lightseekorg/tokenspeed/pull/3805): MXFP4 KV for
  paged MHA. MiniMax's MSA index cache, partial RoPE and sparse attention require
  additional support. The PR's own results also show that lower cache bytes do
  not guarantee higher end-to-end throughput or unchanged accuracy.

This is a scoped overlap check, not an assertion that every repository/PR has
been exhausted. Before a concrete optimization PR, recheck current work in TS,
vLLM and AITER. Start from profile and source review; use compatible existing
work as a prerequisite where appropriate, preserve attribution, and contribute
the new MiniMax-specific improvement separately.

## 9. Do our PRs cover MI355X, and do they affect NVIDIA?

| PR | Hardware scope | Shared-code effect |
| --- | --- | --- |
| [#4305](https://github.com/lightseekorg/tokenspeed/pull/4305) | Vendor-neutral MiniMax MSA configuration fix | Constructs a real MHA configuration for dense attention leaves, forwarding the requested backend and skip-softmax threshold. It applies on NVIDIA too; it is not an AMD-only branch. |
| [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) | New expert provider restricted to AMD gfx950, covering MI350X and MI355X | Adds canonical NVFP4-to-MXFP8 AMD preparation; also corrects index-head replication for TP8 in shared MiniMax code. Depends on #4305. |
| [#4304](https://github.com/lightseekorg/tokenspeed/pull/4304) | Combined implementation plus AMD validation workflow | Overlaps the focused pair. It is not a third independent optimization to stack on top. Workflow runner selection is separate from runtime hardware support. |

**MI355X:** yes, these support changes apply. Earlier MI355X TP4/TP8 serving,
throughput and full GSM8K passed. The newest source was validated on MI350X TP8;
that refreshed source does not yet have a new MI355X validation run. Sharing gfx950
supports portability but does not establish identical throughput.

**NVIDIA:** source review found no redirection into the AMD backend:

- The new provider's registry capability requires vendor `amd` and architecture
  `(9, 5)` exactly. NVIDIA cannot select it.
- The quantization hardware-admission branch still returns capability 100 for
  NVIDIA, preserving the native NVFP4 Blackwell requirement.
- AITER imports occur inside the provider's load/apply functions. NVIDIA
  installs do not acquire an unconditional AITER runtime dependency.
- The new conversion operation is separately named and invoked by AMD weight
  preparation; it does not replace NVIDIA's existing quantization operation.
- For previously valid TP1/2/4 index partitions, the new local-head formula
  gives the same counts. TP8 replication becomes supported. Invalid partitions
  are rejected explicitly.

Nevertheless, #4305 and the index-head fix intentionally touch shared code.
The accurate statement is **the AMD path is isolated and NVIDIA's existing
backend selection is preserved by the inspected diff; NVIDIA GPU regression
has not been demonstrated here**. Required follow-up is MiniMax startup,
prefill/decode, graphs, native NVFP4 selection and output checks on a supported
NVIDIA GPU, including an existing valid TP size and TP8 if available.

## 10. How to turn this into original optimization work

1. Capture actual GPU kernel events, not only Python/CPU spans. Separate
   representative prefill and steady decode windows. Record checkpoint, TP,
   batch rows, input/output lengths, cache hit, graph mode and precision.
2. Rank GPU time, launch count, bytes moved and critical-path gaps. Overlapping
   kernel durations do not sum directly to wall time.
3. Trace the selected dispatcher to the source implementing each expensive
   operation. Confirm that a proposed alternative supports MiniMax semantics.
4. Check duplicate work, then implement one bounded change on a separate
   experimental branch so support and performance changes remain reviewable.
5. On MI350X, validate
   numerics, TP4/TP8 paths, prefix reuse, graphs, cancellation and affected
   release/resume behavior. Keep both runtime guards set to `error`.
6. Run controlled performance comparisons on MI355X.
   Use matched client/workload/precision for an engine comparison. Separately
   report each stack's best configuration if that is the desired product test.
7. Repeat full GSM8K for changes affecting numerical behavior and add suitable
   long-context retrieval checks for attention/cache changes. Publish a PR only
   with measured benefits, limitations and reproducible validation.

## Source map

TS links pin the audited commit. The SA integration is distributed in the
reference image; its links below point to the image source map, which identifies
the files inside that image instead of substituting an unpinned upstream file.

- **Request and model:** [TS gateway][serve], [event loop][event-loop],
  [model forward][model], [communication][comm], [cache ownership][cache-design].
- **Kernels:** [TS expert provider][aiter-provider], [weight preparation][aiter-bridge],
  [sparse attention][msa-kernel], [indexer][indexer]; [SA expert chain][moe-chain],
  [attention integration][vattn], [norm integration][vnorm], [SP prefill][sp-prefill].
- **Speculation:** [TS draft model][tsdraft], [SA draft fusions][vdraft],
  [SA verification and sampling][vspec].
- **Evidence:** [fresh validation run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47753581538),
  [source revisions](minimax-amd-bringup.md#source-revisions),
  [SA results and artifacts](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45233004275/attempts/1).

[config]: https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json
[model]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/models/minimax_m3.py
[serve]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/cli/serve_smg.py
[event-loop]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/design/event-loop.md
[cache-design]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/design/cache-concepts.md
[comm]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/distributed/comm_manager.py
[moe-block]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/layers/moe/block.py
[stream]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/utils/cuda_stream.py
[msa-kernel]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/triton.py
[indexer]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/_triton/indexer.py
[aiter-provider]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/aiter.py
[aiter-bridge]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/aiter/mxfp8.py
[tsdraft]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/models/minimax_m3_dspark.py
[sa-command]: minimax-amd-execution-guide.md#exact-sa-reference-command
[ts-command]: minimax-amd-bringup.md#validated-ts-command
[vnorm]: #sa-image-source-map
[vattn]: #sa-image-source-map
[vmoe]: #sa-image-source-map
[sp-prefill]: #sa-image-source-map
[vdraft]: #sa-image-source-map
[vspec]: #sa-image-source-map
[moe-chain]: #sa-image-source-map
[sparse-layer]: #sa-image-source-map

### SA image source map

These paths are inside the image pinned in Section 1. Obtain that exact public
image when inspecting implementation details. The published SA run links the
execution evidence; these files were read from the image rather than assumed
to match upstream vLLM at another revision.

| Component | Path inside the image |
| --- | --- |
| Norm and collectives | `/opt/ax-overlay/new/vllm/models/minimax_m3/amd/akr_arnorm.py` |
| Attention integration | `/opt/ax-overlay/new/vllm/models/minimax_m3/amd/akr_attn.py` |
| Expert adapter | `/opt/ax-overlay/new/vllm/models/minimax_m3/amd/akr_moe.py` |
| Sequence-parallel prefill | `/opt/ax-overlay/new/vllm/models/minimax_m3/amd/sp_prefill_akr.py` |
| DSpark fusions | `/opt/ax-overlay/new/vllm/models/minimax_m3/amd/dspark_akr_fused.py` |
| DSpark verification and sampling | `/opt/ax-overlay/new/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py` |
| MXFP4 expert chain | `/opt/ax-akr/amd_kernels/moe/mxfp4_h6144_i768_e128_top4/chain.py` |
| Compressed sparse attention | `/opt/ax-akr/amd_kernels/attention/nvfp4_sparse_layer_gqa16_d128_p128_top16/layer.py` |
