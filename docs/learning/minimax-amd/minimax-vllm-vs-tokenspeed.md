# MiniMax: vLLM versus TokenSpeed, step by step

Think of **the same kind of restaurant using two different kitchen systems**.
Both run MiniMax, but the compared setups use different weight formats, memory
choices and drafting settings. The published throughput difference therefore
cannot be explained by the engine name alone.

Read the [model and restaurant guide](minimax-amd-execution-guide.md) first.
This file explains the differences. The [validation guide](minimax-amd-bringup.md)
contains exact commands and evidence.

## 1. What is being compared?

The vLLM side is the optimized image from
[SA run 45233004275, attempt 1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45233004275/attempts/1),
using its single-instance TP4 C64 result. It includes custom AMD kernels.
It does not represent every vLLM installation.

The TS side is the configuration validated at commit
`8cfed308eef2b7b738581156b32760a70c677221`. Fresh MI350X TP8 checks demonstrate
correctness. The throughput figures come from earlier MI355X runs; those are
separately dated in the [validation record](minimax-amd-bringup.md#source-revisions).

**TS already has important optimized paths:** graph replay, sparse attention,
combined projections, MXFP8 matrix operations and eligible fused communication.
The useful question is which remaining work takes time, not whether everything
in one engine is optimized and everything in the other is not.

<details>
<summary>Reference image and source scope</summary>

```text
vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1@sha256:f8e8ab239e5edb7c3070c5802fc7fc0cbb889513bf81183dfc98ce1c77e1dfe1
```

The review read the vLLM overlay and custom `amd_kernels` files extracted from
this image. Generic request handling is explained at the architectural level;
not every generic frontend/scheduler file is included in that extracted overlay.
TS source links pin the audited commit, whose upstream base is
`0e7c82af5597d2687417cdde36f6da68c3441355`. Audit date: December 7, 2026.

</details>

## 2. The model stays recognizable in both engines

Both run a 60-block language model. Every block has sparse attention. The first
3 have dense FFNs; the remaining 57 have 128 routed experts, of which four are
selected per token, plus one shared expert.

The model card reports about 428B total and 23B active parameters. These counts
explain the model's size, not how long a particular engine takes to execute it.
See the [model guide](minimax-amd-execution-guide.md#1-meet-minimax-m31-flash)
for dimensions, decoder diagrams, activations and training disclosures.

A faster kitchen can combine preparation steps, but it must preserve the recipe.
Here the “recipe” includes MiniMax's routing, activation, normalization, position
encoding and cache rules.

## 3. Follow a request from arrival to completion

| Step | SA vLLM | Our TS configuration | Why the difference matters |
| --- | --- | --- | --- |
| Prepare the kitchen | Loads the AMD Quark checkpoint and prepares custom kernels; also loads a draft model. | Loads canonical weights and converts routed experts to MXFP8 once at startup. | File format and runtime precision already differ before requests arrive. |
| Receive the order | vLLM API server with MiniMax reasoning/tool parsers. | SMG gateway prepares text and sends token IDs to the engine. | Frontend behavior affects API compatibility as well as latency. |
| Choose the next work | The engine schedules requests and prompt chunks. | Rust manages requests; a C++ scheduler selects work; a Python thread submits GPU operations. | Good coordination reduces time waiting between GPU calculations. |
| Reuse earlier preparation | Looks for prefix results in GPU and CPU memory. | Reuses GPU prefix results; CPU KV storage is disabled. | A larger cache can avoid recomputing repeated long prompts. |
| Process the prompt | A large prefill budget and specialized attention paths. | 512-token chunks with prefill graph replay. | Different chunk sizes change efficiency and waiting time for other requests. |
| Generate more text | Target calculation plus DSpark drafting and verification. | Target-only decoding with graph replay. | The amount of useful output per target pass differs. |
| Return the answer | Configured to parse MiniMax reasoning and tool output. | Text and streaming work; equivalent MiniMax parser behavior is not validated. | Producing correct text does not prove every API field is supported. |
| Finish or cancel | Retires requests and manages reusable cached prefixes. | Retirement and recovery after disconnect passed the serving checks. | Memory and request slots must become reusable safely. |

A gateway tokenizer cache saves repeated conversion of text into token IDs.
A **KV prefix cache** saves model computation. The word “cache” does not make
these the same feature.

## 4. Inside the GPU work

### Attention: selecting and reading context

Both implementations already use sparse attention. In the librarian analogy,
both select useful passages before the main reading step.

SA stores the main K/V cache and index-key cache in compressed NVFP4 form.
The tested TS path uses BF16. Lower precision can reduce memory traffic and
increase capacity, but requires compatible kernels and accuracy checks.

TS already combines the Q/K/V and index projections, and it already has sparse
prefill plus split decode and merge kernels. Its index scoring, selection and
main attention still have separate work boundaries. SA has additional
shape-dependent ways to chain or fuse these operations.

**Possible improvement:** first measure whether scoring, choosing blocks,
reading them or merging partial results costs most. Then optimize that boundary.
Changing a flag is not enough to create a compatible 4-bit cache.

### FFNs and experts: processing the selected information

Our AMD TS path converts the checkpoint's routed expert weights to MXFP8 at
loading time. AITER then executes the expert calculation. That conversion is
not repeated for every generated token.

SA's eligible Quark path uses a custom native MXFP4 expert chain. It also
combines some routing, quantization and shared-expert work. This means its
`--moe-backend aiter` flag does not tell the whole story about selected kernels.

TS computes routed and shared outputs and then adds them. Avoiding an extra
write, read or addition may help, like completing adjacent preparation at one
station instead of moving bowls back and forth.

**Possible improvement:** create an AMD-compatible way to combine those outputs,
or fuse MiniMax's router with the preparation of its inputs. Preserve sigmoid
routing, correction-bias selection and the exact generalized SwiGLU formula.
Existing kernels for a different model are not automatically compatible.

### Normalization and GPU communication

Both engines can combine cross-GPU reduction, residual addition and normalization.
TS's Iris communication was initialized in the recorded run. A **reduction**
combines partial results from collaborating GPUs.

The remaining opportunity may be an extra conversion or intermediate tensor
between operations. It is not necessary to reimplement a fusion TS already has.
See [TS communication][comm] and [SA norm integration][vnorm].

<details>
<summary>Technical boundaries to preserve during an optimization</summary>

- TS's current AITER provider returns finalized output and declares
  `supports_deferred_finalize=False`. A shared-output fusion may require a new
  provider contract rather than a toggle.
- TS serializes routed/shared branches during HIP graph capture because extra
  stream synchronization was expensive. Removing that guard needs measurements.
- The inspected AMD A4W4 expert registration expects standard SwiGLU. MiniMax
  requires alpha 1.702, upper-clamped gate, bounded up branch and an up offset of 1.
- Canonical NVFP4 and Quark MXFP4 have different scale/layout contracts. Native
  FP4 execution needs a compatible loader, activation and TP geometry.
- The portable MSA path has FP8 main-K/V signatures, but the tested baseline is
  BF16. A lower-precision experiment must establish selection, scaling and accuracy.
- Some SA attention-output, indexer and norm fusions have batch-shape or graph-mode
  conditions. The code existing does not mean every request uses it.
- Source supports some reuse of index choices across layers. Its use is not
  established by the reference command, and it should not be treated as an exact fusion.

The [source map](#source-map) identifies the implementations.

</details>

## 5. Graphs, parallel work and memory

| Technique | Status and interpretation |
| --- | --- |
| Decode graphs | Both use graph execution: a rehearsed worklist reduces CPU launch overhead. |
| Prefill graphs | TS's fresh TP8 log confirms replay, not just capture. SA has graph machinery too, but not every prefill route is necessarily captured. |
| Planning while GPUs work | TS overlaps host planning with GPU execution. Its resolved in-flight depth is 1, not multiple simultaneous independent forwards. |
| Mixed prefill/decode batches | Disabled in our TS configuration. Tests with different request lengths do not prove that this scheduling mode was enabled. |
| GPU prefix caching | Enabled in both. The amount of useful reuse depends on the workload. |
| CPU cache tier | SA uses a 1.349 TB CPU KV budget. TS's tested command disables its KV store. |
| TP4 and TP8 | TS supports both. The SA comparison point uses TP4. More GPUs can add coordination overhead and make local matrix operations smaller. |
| Whole-layer monokernel | Not engaged in our MiniMax TS path. SA's recorded configuration also says `monokernel=False`. |

SA has a specialized **sequence-parallel prefill** path: it divides long-prompt
work across four GPUs and changes how they exchange results. Think of dividing
a large preparation job among stations. This also duplicates some weights and
uses extra memory; copying only SA's larger batch-token limit does not reproduce it.

SA also enables **dual batch overlap (DBO)**, intended to overlap eligible work
from microbatches. Its decode threshold is 32768 tokens. C64 with three draft
positions plus one target position is roughly 256 verification rows, far below
that threshold. The flag alone therefore does not explain the C64 decode result.

The reference's indexer splitting and long-prefill optimizations have specific
TP4 requirements. With TP8, the local attention/expert dimensions change and
KV heads are replicated. Each new path needs its own validation.

## 6. Drafting and user-visible features

**DSpark is the assistant preparing likely next courses.** It proposes tokens;
the target model verifies them. A successful proposal can yield more useful
output per target pass, but drafting and verification have their own costs.

The release includes a five-layer draft. TS has draft-model code, but our current
AMD baseline does not run it. Loading, attention, verification, acceptance,
cache rollback and accuracy need separate checks.

SA uses three draft tokens and **synthetic acceptance length 2.88**. That is a
configured benchmarking policy, not a measurement of natural acceptance. Do
not divide SA's throughput by 2.88 to manufacture a target-only estimate.

| User feature | Evidence in this comparison |
| --- | --- |
| Plain text and streaming | Fresh TS checks passed. |
| MiniMax reasoning fields and tool calls | SA configures parsers. TS's observed text retains reasoning markers; parser parity is unverified. |
| Probabilistic sampling | SA uses probabilistic draft sampling. Our TS runs use greedy sampling, so they do not validate equivalent sampling behavior. |
| Structured JSON or detailed log probabilities | Framework support is not the same as validation of this model/backend combination. |
| Images and video | The released model supports them. The compared tests are text-only. |
| Very long context | The model allows about 1M positions; our fresh TS serving limit was 10240. The checks do not certify 128K or 1M serving. |

## 7. Configuration and throughput differences

Use the [TS command](minimax-amd-bringup.md#validated-ts-command) and
[SA command](minimax-amd-bringup.md#exact-sa-reference-command) for exact settings.
The following throughput comparison uses the earlier **MI355X TP4** benchmark,
not the fresh MI350X correctness test.

| Item | SA MI355X TP4 C64 | TS MI355X TP4 C64 |
| --- | ---: | ---: |
| Total output tokens/s | 3150.1185 | 1885.2177 |
| Output tokens/s/GPU | 787.5296 | 471.3044 |
| Input tokens/s, including reused input | 448575.9280 | 15081.74 |
| Input length | Mean 143806.55 | Fixed 8192 |
| Actual output length | Mean 1009.88 | Fixed 1024 |
| Prefix reuse | 96.864%, GPU + CPU | 69.995%, GPU |
| Expert execution | Native MXFP4 | MXFP8 |
| Main/index KV | NVFP4 / NVFP4 | BF16 / BF16 |
| Drafting | DSpark, synthetic acceptance | Disabled |
| Measurement | About 3607.54 seconds | 300 seconds of submissions, then drain; drain included |

TS's output rate is **59.85%** of the SA number. That is a useful reference,
but it does not isolate engine efficiency. In the restaurant analogy, the
kitchens have different orders, preparation already available and assistants.

SA's cache report attributes 88.896% to GPU and 7.968% to CPU, totaling 96.864%.
Its theoretical 97.294% hit rate is a different field. Our fresh repeated-prompt
serving check reached 98.4375%, but that is another test—not the benchmark above.

A fair engine experiment should hold GPU count/type, client, prompts, output
limits, cache reuse, precision, sampling, speculation and measurement rules fixed.
A comparison of each stack's best setup is also useful, provided the differences,
answer quality and latency are reported.

## 8. Which improvements are worth investigating?

A **profile** is a timed record of actual GPU work. It is like watching which
station creates the queue, rather than assuming the busiest-looking station
is the bottleneck. No new GPU-duration profile or new speedup is claimed here.

| Candidate | Simple goal | What makes it more than a flag change |
| --- | --- | --- |
| Routed/shared output fusion | Avoid carrying intermediate results between steps. | The AMD provider must expose a compatible output-combination contract. |
| Router plus input preparation | Score experts and prepare their inputs with fewer passes. | Preserve MiniMax's exact scoring, bias, scaling and activation rules. |
| Sparse index/attention improvements | Make the librarian and reader cooperate with less overhead. | Preserve selected blocks, causality and cache behavior across lengths and TP sizes. |
| FP8 main KV | Use a more compact reference file. | Validate scales, actual kernel selection, accuracy and prefix reuse. |
| Further projection/norm fusion | Avoid unnecessary conversions and intermediate tensors. | Preserve rounding, RoPE and cache writes. |
| Prefill tuning | Choose useful preparation chunk sizes. | Measure both prompt latency and interference with ongoing decode. |
| CPU KV storage | Keep more reusable preparation outside GPU memory. | Handle transfer, eviction, cancellation and memory ownership correctly. |
| Native FP4 experts or 4-bit KV | Reduce storage and traffic further. | Requires compatible formats, kernels and renewed accuracy tests. |
| Natural-acceptance DSpark | Obtain more useful output per target pass. | Correct drafting, verification and rollback must be demonstrated. |

These are investigation candidates, not promises of a particular TPS gain.
Start with a valid profile, follow the selected code path, change one thing,
check correctness, then measure end-to-end performance on MI355X.

Related work was checked to avoid duplication: [TS #4212](https://github.com/lightseekorg/tokenspeed/pull/4212)
fuses softmax routing for a different model, while MiniMax uses sigmoid plus
correction bias. [TS #3805](https://github.com/lightseekorg/tokenspeed/pull/3805)
adds compressed paged MHA KV; MiniMax's sparse attention and index cache need
additional support. Compatible pieces may be prerequisites, but neither is a
complete drop-in MiniMax solution. Recheck TS, vLLM and AITER PRs before proposing
new implementation work.

## 9. MI355X support and NVIDIA isolation

The AMD provider targets **gfx950**, shared by MI350X and MI355X. The current
combined runtime/kernel/setup implementations have now passed full MI355X
GSM8K at TP4 and TP8. See the
[current validation and timing table](minimax-amd-bringup.md#current-mi355x-validation).
The source audit below and its older serving checks remain tied to their
recorded revisions; the new accuracy runs do not remeasure fixed-length speed.

- [#4305](https://github.com/lightseekorg/tokenspeed/pull/4305) fixes attention
  configuration in shared code, so it applies on NVIDIA as well.
- [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) adds the AMD expert
  provider and corrects shared TP8 index-head replication. It depends on #4305.
- [#4304](https://github.com/lightseekorg/tokenspeed/pull/4304) now contains
  shared declarative CI tasks and depends on #4305/#4306. Its earlier combined
  implementation is the historical validation source linked in this audit.

The AMD expert provider cannot be selected on NVIDIA. NVIDIA keeps its existing
native NVFP4 requirement, and importing TS does not force an AITER dependency.
However, the shared correctness fixes still deserve NVIDIA testing. **Source
isolation is established; an NVIDIA GPU regression pass is not.**

## 10. What the evidence proves

The earlier [MI350X TP8 run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47753581538)
passed 64 kernel/model tests, 3 chat-answer checks and 8 serving checks, including
prefix reuse, streaming, rejection, disconnect recovery and prefill graph replay.
Current MI355X qualification covers all 1,319 GSM8K questions: TP4 scored
97.195% and TP8 96.588%. It validates the combined public PR implementations;
it does not establish the performance of separate experimental optimizations.

Keep four claims separate:

1. **Exists:** source code contains the feature.
2. **Selected:** configuration and dispatch choose it.
3. **Observed:** logs or a trace confirm execution.
4. **Improved:** a controlled before/after measurement shows a benefit.

A function name establishes neither execution nor speed. A successful HTTP
response establishes neither full model accuracy nor complete API compatibility.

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
[sa-command]: minimax-amd-bringup.md#exact-sa-reference-command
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
