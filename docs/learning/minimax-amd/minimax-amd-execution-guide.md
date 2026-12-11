# Understanding MiniMax and TokenSpeed

**MiniMax is the trained model. TokenSpeed is the software that runs its
calculations efficiently on GPUs.** Changing TS's scheduling does not add
knowledge to MiniMax; it changes how efficiently the model serves users.

Start here, then read [vLLM versus TS](minimax-vllm-vs-tokenspeed.md) for the
implementation comparison. Use [validation and reproduction](minimax-amd-bringup.md)
for commands and test evidence. Another document is a short
[before-and-after explanation of the four PRs](minimax-amd-pr-overview.md).

## Go deeper: learn the execution frameworks

These three additional guides take you from the analogy to the implementation.
They include diagrams, small math reminders, pinned source links, debugging
checkpoints, and coding exercises. Read **vLLM first** for the broad foundation,
then compare the same ideas in TS and SGLang.

| Guide | Main focus |
| --- | --- |
| [vLLM: execution and coding](vllm-execution-and-coding-guide.md) | Full request lifecycle, scheduling, paged KV, model/kernels, distributed execution, profiling, and a six-stage path to writing components. |
| [TokenSpeed: execution and coding](tokenspeed-execution-and-coding-guide.md) | Rust control loop, C++ scheduler, Python forward thread, cache ownership, kernel registry, graph execution, and MiniMax paths. |
| [SGLang: execution and coding](sglang-execution-and-coding-guide.md) | Tokenizer/scheduler flow, radix and hierarchical caching, overlap, model runners, and backend development. |

The framework guides describe their pinned source revisions; they do not update
the older GPU validation records or establish a new cross-framework benchmark.

**Reading after a long break?** Follow the pictures and the short **math reminders**
first. Each animated flow has a still version; expand **Play the flow** to watch,
then collapse it to hide the motion. Blue highlights the stage being explained.
The animations show logical steps, not measured GPU timings or kernel boundaries.
Open an image on its own if you want a larger view.

## Reading map

1. [Meet the model](#1-meet-minimax-m31-flash)
2. [Compare it with a simple Transformer](#2-how-it-differs-from-a-simple-transformer)
3. [Look inside its decoder blocks](#3-inside-the-60-decoder-blocks)
4. [Understand FFNs, experts and activations](#4-ffns-experts-and-activations)
5. [Understand sparse attention](#5-attention-as-a-research-librarian)
6. [Read parameter and training numbers correctly](#6-parameters-and-training)
7. [Follow TS through a restaurant analogy](#7-tokenspeed-as-a-restaurant)
8. [Understand its speed techniques](#8-the-tricks-that-make-serving-faster)
9. [Interpret performance](#9-reading-performance-numbers)
10. [Check sources and try the exercises](#10-sources-and-learning-exercises)

## 1. Meet MiniMax-M3.1-Flash

The released model takes text, images or video and produces text. Our AMD tests
exercised text; they do not establish that every multimodal feature works in
the tested TS configuration.

A **token** is a small piece of text: sometimes a word, sometimes part of a word
or punctuation. A **parameter** is a learned number stored in the model's
weights. An **activation** is an intermediate number produced during a calculation.

| Detail | Value | Plain meaning |
| --- | --- | --- |
| Published total parameters | About **428 billion** | The full collection of learned numbers. |
| Published active parameters | About **23 billion per token** | A selected part of the model is used for each token. |
| Target decoder blocks | **60** | The representation passes through 60 processing stages. |
| Hidden width | **6144** | Each text position carries a working vector of 6144 numbers between stages. |
| Vocabulary | **200064 tokens** | The possible token IDs used by the text model. |
| First 3 blocks | Sparse attention + dense FFN | Every token uses the same FFN within each of these blocks. |
| Remaining 57 blocks | Sparse attention + MoE FFN | Each token uses 4 selected experts and 1 shared expert per block. |
| Routed experts per MoE block | **128** | Each block has its own expert collection. |
| Main attention heads | **64 query heads, 4 KV heads** | Several views of the context share fewer stored keys and values. |
| Context | Advertised up to **1M tokens** | The config allows 1048576 positions; a serving setup may allow fewer. |
| Separate vision encoder | **32 layers** | Processes visual inputs before their features enter the text backbone. |
| Separate DSpark draft | **5 layers** | Proposes tokens when speculative decoding is enabled. |

The vision and draft layers are separate components. They do not make this a
97-block target decoder. Our current TS baseline does not run the draft model.

Sources: the [official model card][card], [target config][config] and
[draft config][draft-config], pinned to the evaluated release.

<details>
<summary>Optional: the separate vision and draft components</summary>

The vision encoder turns image/video patches into features. A projection then
maps them into the language model's representation, like translating a picture
into notes the text-processing system can use.

| Vision setting | Pinned value |
| --- | ---: |
| Encoder layers | 32 |
| Hidden width | 1280 |
| Attention heads | 16 |
| FFN intermediate width | 5120 |
| Patch size | 14 pixels |
| Projection into language-model width | 6144 |
| Activation | GELU |

The five-layer DSpark draft has dense FFNs and a 4096-token sliding attention
window. Its configuration takes features from target layer indices
`3, 17, 31, 45, 59`, counted from zero. These are helper inputs to drafting,
not additional target decoder blocks. Drafting is disabled in our TS baseline.

</details>

## 2. How it differs from a simple Transformer

MiniMax still follows the Transformer idea: **attention exchanges information
between positions; feed-forward networks transform each position's vector**.

Here, the comparison is with a simple GPT-style **dense decoder-only
Transformer**. The original 2017 Transformer had an encoder and a decoder,
which is a different arrangement. Modern dense models also use some of the
techniques below; these are design choices, not features exclusive to MiniMax.

| Question | Simple dense decoder | MiniMax-M3.1-Flash |
| --- | --- | --- |
| Where does a token look for context? | Full causal attention considers all earlier positions. | A small indexer chooses context blocks; main attention reads those blocks. |
| Which FFN processes it? | One dense FFN per layer processes every token. | Three blocks use dense FFNs; 57 select experts plus a shared expert. |
| Which weights are used? | Most computational weights in a layer are used each time. | Many experts are stored, but only a few execute for one token. |
| How is attention memory shared? | Ordinary multi-head attention gives each query head its own K/V heads. | Groups of 16 query heads share one K/V head. |
| How are values kept well scaled? | Normalization; often LayerNorm in older designs. | Gemma-style RMSNorm, plus query/key normalization. |
| How is position represented? | Depends on the model; the original added positional signals. | RoPE rotates part of the query/key vectors according to position. |
| What inputs are supported? | Text in this simple example. | Text, images and video, using an additional vision path. |

Think of a dense FFN as sending every case to one large department. MoE sends
each case to a selected team. Sparse attention is a separate choice: which
records that team should consult.

The official card lists three changes from **MiniMax-M3 to M3.1-Flash**:

- The first three full-attention layers became sparse, making all 60 sparse.
- Routed experts and attention paths use quantization-aware training.
- DSpark replaced the earlier EAGLE-like speculative approach.

The first three **FFNs remain dense**. Dense FFN and dense attention mean
different things.

## 3. Inside the 60 decoder blocks

An **embedding table** first turns token IDs into vectors. Think of looking up
an initial worksheet for each token. Every decoder block revises those worksheets
using the context and its learned weights.

![Model flow: embed token IDs, pass through 3 sparse-attention/dense-FFN blocks and 57 sparse-attention/MoE blocks, normalize, score the vocabulary and choose a token.](assets/model-overview.png)

Inside each target block:

![Decoder block: attention updates x, add the original x to get h, the FFN updates h, then add h back to get y. Side arrows carry the residual vectors around the calculations.](assets/decoder-block.png)

<details>
<summary>Play the flow: one token's vector through a decoder block</summary>

![Six-stage animation highlighting the incoming vector, attention, first residual addition, FFN, second residual addition and next block.](assets/decoder-block.gif)

</details>

> **Math reminder — keep the draft, add the revision.**
> `h = x + attention_update`, then `y = h + FFN_update`.
> For one made-up coordinate: `10 + 2 = 12`, then `12 + (-1) = 11`.
> The real operations update all 6144 coordinates. `Norm` means normalization.

The additions are **residual connections**. Imagine adding revisions to a draft
instead of discarding the draft at every step. Earlier information has a direct
route forward.

**Normalization** is like keeping microphone levels within a useful range before
the next processing step. RMSNorm scales a vector using its root-mean-square
value. Gemma-style RMSNorm uses a learned `1 + weight` scale. Unlike LayerNorm,
it does not subtract the vector's mean.

> **Tiny RMSNorm example:** `RMS([3, 4]) = sqrt((9 + 16) / 2) ≈ 3.54`.
> Dividing by that gives approximately `[0.85, 1.13]`. This toy calculation
> leaves out the small numerical epsilon and learned scale; it shows the rescaling.

The diagram shows the mathematics. An implementation may combine an addition,
normalization and cross-GPU communication into one **kernel**, meaning a function
that runs on the GPU. Combining operations does not remove their mathematical jobs.

After block 60, the final normalization and vocabulary projection produce
**logits**: scores for possible next tokens. Greedy sampling picks the highest
score. Probabilistic sampling can choose another token according to its settings.
The input embedding and output projection have separate weights in this model.

## 4. FFNs, experts and activations

### What an FFN does

An **FFN**, or feed-forward network, transforms the vector at each position.
Attention gathers context from other positions; the FFN processes the resulting
features at that position.

MiniMax uses a gated FFN with three learned matrix operations:

1. **Gate projection:** determines how strongly features pass.
2. **Up projection:** produces candidate features.
3. **Down projection:** maps the gated features back to the 6144-number vector.

Think of the gate as adjustable valves. An activation function makes the
transformation nonlinear; without nonlinearities, stacks of matrix operations
would have much less expressive power.

| FFN location | Intermediate width | Used by one token |
| --- | ---: | --- |
| Each of the first 3 dense blocks | 12288 | Its one dense FFN. |
| Each routed expert | 3072 | Four selected experts per MoE block. |
| Each shared expert | 3072 | Always, in each MoE block. |

An expert maps `6144 -> gate/up features of width 3072 -> 6144`. Gate and up are
separate feature sets, even when one kernel computes them together. A projection
can change width; it does not have to preserve the input dimension.

### How MoE chooses experts

**MoE means mixture of experts.** An expert here is an FFN, not a separate chatbot.
The code does not label experts “math” or “coding”; any specialization is learned.

In each of the 57 MoE blocks:

1. A small **router** scores all 128 experts for the token.
2. It chooses four experts.
3. Those four and the shared expert process the vector.
4. Their outputs are weighted and combined.

It is like asking four selected specialists and one general reviewer to
contribute to a case. The next token may choose a different team. The next block
has a different collection of experts.

There are `57 x 128 = 7296` routed expert instances and 57 shared instances.
A token uses four routed experts **in each MoE block**, not four across the
whole model. A batch of many tokens may collectively use many more experts.

![MoE example: the router selects four blue squares from 128 stored routed experts; one shared expert also runs, and their outputs are combined.](assets/expert-routing.png)

<details>
<summary>Play the flow: choose experts, compute, combine</summary>

![Animation showing the token vector arriving, the router scoring 128 experts, four being selected, four plus the shared expert computing, and their outputs being combined.](assets/expert-routing.gif)

The highlighted expert IDs are illustrative. The model learns which experts
to choose for each token and block. The stages do not imply that routed and
shared expert kernels must execute serially.

</details>

> **Math reminder — mix contributions, rather than choosing one answer.**
> Suppose the four normalized routing weights are `[0.4, 0.3, 0.2, 0.1]` and
> one coordinate of their outputs is `[10, 20, 30, 40]`.
> The weighted sum is `4 + 6 + 6 + 4 = 20`.
> MiniMax's routed scale is 2: `2 × 20 = 40`. If the shared output is 3,
> the combined FFN output is `40 + 3 = 43`, before the residual addition.

These are invented scalar values to show the operation. The real outputs are
vectors. The shared expert is added separately; it is not a fifth top-4 weight.

<details>
<summary>Optional: the exact routing and activation rules</summary>

Routing uses sigmoid scores. Correction bias influences which experts are
selected. Their original, unbiased scores are normalized and multiplied by
the routed scale of 2. Softmax routing would change the calculation.

MiniMax uses **SwiGLU-OAI**, with alpha 1.702 and limit 7:

```text
gate = minimum(raw_gate, 7)       # upper clamp only
up   = clamp(raw_up, -7, 7)
features = gate * sigmoid(1.702 * gate) * (up + 1)
output = down_projection(features)
```

The `+1`, alpha and different clipping rules matter. Ordinary `SiLU(gate) * up`
is not a compatible replacement. The target dense, shared and routed FFNs use
these semantics. The separate vision configuration uses GELU.

See the pinned [activation code][activation] and [model code][model].

</details>

## 5. Attention as a research librarian

Imagine answering a question from a long file. A full-attention reader compares
the question with every earlier passage. MiniMax adds a lightweight librarian,
the **indexer**, to choose promising groups of passages first. Main attention
then studies those passages in more detail.

- **Query (Q):** what this position is looking for.
- **Key (K):** a representation used to match a stored position.
- **Value (V):** the information brought back from that position.

These are numerical vectors, not literal questions and labels.

**MiniMax Sparse Attention (MSA)** groups context into 128-token blocks. Each
query and attention group selects up to 16 blocks: at most `16 x 128 = 2048`
positions for main attention before causal masking. The current local block is
included within that budget. Different groups can choose different blocks.

**Selecting 2048 positions does not mean storing only 2048 positions.** The
indexer still searches the visible context; future tokens may choose different
blocks. MSA reduces expensive main attention work, but does not make all
long-context computation and cache storage constant-sized.

> **Math reminder — choose pages, then read them.**
> A 128K context contains `131072 / 128 = 1024` blocks.
> Reading 16 selected blocks means at most `16 × 128 = 2048` positions per
> query/group before masking. The indexer still searches the context, so this
> does not promise a 64× end-to-end speedup.

**Grouped-query attention (GQA)** is like several readers sharing a reference
file. MiniMax has 64 query heads and 4 KV heads: 16 query heads share each KV
head. Its indexer has 4 query heads and one shared index-key head.

**RoPE** encodes position by rotating vector components according to token
position—like putting position markings on reference material. MiniMax rotates
64 of the 128 dimensions in each head.

<details>
<summary>Optional: attention dimensions before splitting work across GPUs</summary>

| Item | Width |
| --- | ---: |
| Incoming hidden vector | 6144 |
| Q projection | 64 x 128 = 8192 |
| K projection | 4 x 128 = 512 |
| V projection | 4 x 128 = 512 |
| Index-Q projection | 4 x 128 = 512 |
| Index-K projection | 1 x 128 = 128 |
| Attention output projection | 8192 back to 6144 |

A Q projection wider than the hidden vector is valid: projections map between
those spaces. Kernel changes must preserve normalization, partial RoPE, causal
masking, cache writes and block selection.

</details>

## 6. Parameters and training

### Total parameters versus active parameters

The official card reports **about 428B total and 23B active parameters**. Think
of a library: a query consults part of the collection, but the rest still has
to be stored somewhere.

The 23B number is not a storage requirement. It also does not imply exactly
`428 / 23` times the speed of a dense model. Attention, routing, memory reads
and communication still cost time.

One expert's main matrices can be counted directly:

```text
3 matrices x hidden width x expert width
= 3 x 6144 x 3072
= 56,623,104 parameters, about 56.6 million
```

| Derived FFN count | Parameters, excluding small auxiliary values |
| --- | ---: |
| One routed or shared expert | 56.623 million |
| 128 routed experts in one block | 7.248 billion |
| Its one shared expert | 56.623 million |
| Four selected experts plus shared, in one block | 283.116 million |
| All routed expert matrices across 57 blocks | 413.122 billion |
| All shared expert matrices across 57 blocks | 3.228 billion |
| One dense FFN of width 12288 | 226.492 million |

These are counts of specific matrices, not a new official whole-model count.
The complete model also has attention, indexer, embedding, output, normalization
and multimodal components. The draft is separate; do not add or subtract it from
the published headline without an explicit counting convention.

**Parameters are not bytes.** BF16 usually stores a weight in 2 bytes. Packed
FP4 can store two values in 1 byte, plus scales and metadata. Counting storage
array elements therefore does not give the original learned-weight count.
Our AMD provider converts routed weights to MXFP8, so serving memory can differ
from checkpoint size. KV cache and temporary workspaces also need memory.

### What is known about training?

**A training duration in hours for M3.1-Flash could not be verified from the
official card, configuration or linked MSA paper.** It would be misleading to
calculate one from the parameter count or an inference benchmark.

| Question | What the reviewed sources establish |
| --- | --- |
| How many hours or days did M3.1-Flash train? | Not disclosed in these sources. |
| How many GPU-hours, GPUs or which training cluster? | Not disclosed for this release in these sources. |
| How many pretraining tokens did it use? | Not established for this release by these sources. |
| Was low precision considered during training? | Yes: the card states quantization-aware training for routed experts and attention paths. |
| How does the indexer learn? | The MSA paper describes aligning its scores with main attention, with warmup and controlled gradient flow. |
| Does the paper's 3T-token experiment describe this model? | No: it describes a separate approximately 109B, 41-layer experimental model. |
| Is the full pretraining/SFT/RL schedule published here? | Not in the reviewed release material. |

In that table, **SFT** means supervised fine-tuning: learning from example
responses. **RL** means reinforcement learning: improving behavior using a
reward signal. These definitions explain the terms; they are not a claim about
the undisclosed schedule of this release.

**Quantization-aware training** is like practicing with the limited-precision
measuring tools you plan to use later. The model learns while experiencing
quantization effects. That does not guarantee every later conversion preserves
accuracy.

The paper's indexer training is like teaching a librarian which passages a
careful reader found useful. This learning happens during training; the inference
server is not retraining the librarian on each request.

Training changes learned weights. Serving uses those weights to answer requests.
**GPU-hours** also differ from elapsed hours: 1000 GPUs running for 24 hours use
24000 GPU-hours. That example is arithmetic, not MiniMax's training history.

## 7. TokenSpeed as a restaurant

Imagine a restaurant serving a long tasting menu, one small course at a time.
Each diner is a request; each arriving course represents another generated token.
This analogy explains coordination, not how a neural network thinks.

| Restaurant role | TS component | Actual job |
| --- | --- | --- |
| Reception | SMG gateway | Receives the API request, prepares the prompt and turns text into token IDs. |
| Order manager | Rust control loop | Tracks requests, progress, completion and cancellation. |
| Head chef planning the next round | C++ scheduler | Chooses requests to advance within token and cache budgets. |
| Kitchen dispatcher | Python forward thread | Prepares the selected calculation and submits GPU work. |
| Cooking stations | GPUs | Execute attention, FFNs and other numerical operations. |
| Learned recipe collection | Model weights | Provides the learned numbers used in those operations. |
| Prepared ingredients for an identical opening order | Prefix KV cache | Reuses earlier prompt calculations when the token prefix matches. |
| Service counter | Output handling and gateway | Converts generated IDs into text and streams it back. |

The programming languages are implementation choices, not magic speed guarantees.
Separating request management from execution lets the host prepare work while
the GPUs calculate. A **forward pass** is one execution through the model for
the selected batch of token positions.

### Follow one order

1. Reception prepares your prompt and sends token IDs to the engine.
2. The scheduler checks capacity and looks for an already-computed prefix.
3. GPUs process the uncached prompt. This is **prefill**: preparing the order.
4. The model chooses a token, adds it to the context and continues. This is
   **decode**: producing the next course, then the next.
5. TS streams text back. Finished or cancelled requests retire; reusable prefix
   blocks may remain cached while active request resources are released.

![Serving flow: match the prompt prefix, prefill uncached positions, choose and stream a token, then loop between decode and token selection until stopping. The right exit releases the request.](assets/serving-loop.png)

<details>
<summary>Play the flow: prefill once, decode repeatedly</summary>

![Animation following prefix lookup and prefill, then two trips around the decode/token-selection loop before the request finishes.](assets/serving-loop.gif)

</details>

The scheduler assembles each round across active requests; this picture follows
one request. Prefill can run in several chunks. Its final scores select the
first output token. A later decode pass processes that emitted token, reuses
cached earlier keys/values and produces scores for the next token. This is
ordinary target-only decoding; speculation can accept several tokens per round.

> **Math reminder — reuse the opening, calculate the rest.**
> If an 8192-token prompt has 5734 reusable prefix tokens, then
> `8192 − 5734 = 2458` prompt positions need new prefill work.
> `5734 / 8192 ≈ 70%` is the reusable fraction, not a promised 70% latency cut.
> Later attention still reads cached context. Real cache matching is also
> constrained by block boundaries; this is an idealized example.

**Batching** is cooking for several diners in one round. It can use the equipment
more efficiently, while each diner still has an independent request.
**Continuous batching** lets completed requests leave and new work join as
serving progresses, rather than waiting for the whole original group to finish.

## 8. The tricks that make serving faster

| Technique | Analogy | What it saves—and what it does not |
| --- | --- | --- |
| Prefix caching | Reuse prepared ingredients for an identical opening order. | Skips repeated prompt computation; it does not cache the whole answer or remove later attention over the context. |
| Graph replay | Reuse a rehearsed kitchen worklist. | Saves repeated CPU launch/setup work; GPUs still compute new values. |
| Kernel fusion | One station performs several adjacent preparation steps. | Can avoid extra launches and intermediate memory writes/reads. |
| Chunked prefill | Prepare a huge order in portions. | Limits one prompt's work per chunk; small chunks add overhead, while large chunks can delay other work. |
| CPU/GPU overlap | Plan the next round while this round cooks. | Can hide host preparation; it does not imply simultaneous independent model forwards. |
| Tensor parallelism, TP | Several stations cooperate on one large dish. | Splits work and weights across GPUs, but adds communication. |
| Low precision | Use compact measurements with carefully chosen scales. | Reduces some storage and arithmetic costs; accuracy needs checking. |
| Speculative decoding | An assistant prepares likely next courses for inspection. | A draft proposes tokens and the target verifies them; benefit depends on acceptance and overhead. |

### Three distinctions that prevent confusion

**Prefix caching reuses results; graph replay reuses the worklist.** Both can
be used together.

**TP8 means eight GPUs cooperate on one model instance.** It does not mean
eight separate servers or guarantee twice TP4's speed. This MiniMax model has
only four KV heads, so TP8 replicates them. Each GPU's KV storage does not simply
halve compared with TP4.

**A feature existing in TS does not prove this run used it.** The audited
configuration engages prefill/decode graphs, GPU prefix caching, MXFP8 experts
and eligible fused communication. CPU KV storage and DSpark are disabled.
MiniMax does not use TS's whole-layer monokernel path, which tries to execute
much of a decoder block within one persistent GPU launch.

“Speed of Light” means approaching the hardware's practical limit for a given
workload. A busy kitchen can still waste time moving ingredients or waiting for
another station. Similarly, high GPU utilization alone does not prove efficient
execution. A GPU profile separates calculation, memory traffic, communication
and idle gaps.

## 9. Reading performance numbers

| Metric | Restaurant interpretation | Meaning |
| --- | --- | --- |
| Total output tokens/s | Courses served by the restaurant per second. | Aggregate useful output throughput. |
| Output tokens/s/GPU | Courses per station, averaged over assigned stations. | Total throughput divided by GPU count. |
| TTFT: time to first token | Time until the first course. | Queueing and processing before the first token. |
| Time per output token | Waiting between later courses. | How quickly the user sees the answer continue. |
| Concurrency | Diners being served at the same time. | Simultaneously active client requests. |

More concurrency can raise total throughput while increasing an individual
user's wait. Both can happen together.

> **Math reminder — distinguish one person's speed from the whole server.**
> A steady `20 ms/token` means `1000 / 20 = 50 tokens/s` per user.
> With 8 users decoding at that rate, the ideal steady total is
> `8 × 50 = 400 tokens/s`, or `400 / 4 = 100 tokens/s/GPU` on TP4.
> A complete benchmark also includes prefill, uneven finishes and drain,
> so its measured average can be lower. These are teaching numbers.

An earlier MI355X TP4/full-graph C64 run produced **1885.2177 output tokens/s**,
or **471.3044 per GPU**. SA's TP4 C64 reference reports **3150.1185 total**,
or **787.5296 per GPU**. The ratio is about **59.85%**, but workload, precision,
cache reuse and speculation differ. It is a progress reference, not a controlled
measurement of engine speed.

Input throughput can count reused prompt tokens; it does not necessarily count
newly computed prompt tokens. The [comparison guide](minimax-vllm-vs-tokenspeed.md#7-configuration-and-throughput-differences)
explains the differences. The [validation guide](minimax-amd-bringup.md) links the runs.

## 10. Sources and learning exercises

Architecture facts use the pinned official release. Source review and execution
evidence were audited on December 7, 2026. The MSA paper explains the attention
method; its training experiment is not the released model's training history.

- [Official model card][card]: published size, capabilities and changes from M3.
- [Target config][config]: decoder, FFN, attention, vision and precision settings.
- [Draft config][draft-config]: the separate five-layer DSpark model.
- [MSA paper][paper]: sparse attention and research training experiments.
- [TS model][model], [activation code][activation] and [event-loop design][event-loop]: the implementation behind the explanations.

Try explaining these aloud:

1. Why can a 428B model use about 23B parameters per token and still need much memory?
2. What does attention do that an FFN does not?
3. How are choosing context blocks and choosing experts different?
4. Why does graph replay still require GPU calculation?
5. How can total throughput improve while one user's answer arrives more slowly?
6. Why can't inference throughput tell us how many hours the model trained?

[card]: https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/README.md
[config]: https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json
[draft-config]: https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/dspark/config.json
[paper]: https://arxiv.org/html/2606.13392v2
[model]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/models/minimax_m3.py
[activation]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/python/tokenspeed/runtime/layers/activation.py
[event-loop]: https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/design/event-loop.md
