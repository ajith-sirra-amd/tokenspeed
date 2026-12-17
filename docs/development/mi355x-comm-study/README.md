# MI355X all-reduce and GPU-GPU communication: GLM-5.3 and MiniMax-M3.1

A static (no-GPU) study of decode communication on MI355X for GLM-5.3 and
MiniMax-M3.1-Flash, starting from upstream TokenSpeed `main` (61462b2b). No
MI350X/MI355X was used. Code changes are compiled offline or syntax-checked
only, and every gain below is an estimate.

Contents:

- This file: findings, changes on this branch, ranked actions.
- [appendix-fabric-allreduce.md](appendix-fabric-allreduce.md): MI355X fabric
  facts with sources, the AMD all-reduce code map, a calibrated latency model
  for one-shot and two-shot protocols at TP4/TP8, and proposals P1-P10.
- [appendix-glm53.md](appendix-glm53.md): GLM-5.3 and GLM-5.3-Flash dimensions,
  the decode-layer communication trace and per-step collective counts.

Both appendices are working notes. Where they say a call site was "not
traced", section 2 below traces it.

## 1. MI355X fabric in one paragraph

Eight GPUs in an OAM platform are a full mesh of seven xGMI links per GPU, with
no switch. AMD lists 144 GB/s bidirectional per link (third parties 153.6);
the only 8-way collective measurement found is 537.6 GB/s aggregate. There is
no multicast and no published peer-store latency, so every TokenSpeed AMD
collective is software: Iris symmetric-heap kernels that store into peers'
memory and spin on mailbox words. The repository's own measurements put a
fused all-reduce + residual + RMSNorm (row-owned Lamport, two phases) at
9-12 us for 32 rows, 16 us for 64 and 20 us for 128 rows of width 6144 at TP4.
The bandwidth floor at 128 rows is about 10 us, so roughly half of each launch
is synchronization and fixed cost, not bytes. Fewer and fuller collectives
therefore beat faster links.

## 2. Where the decode communication actually goes (MiniMax, measured)

From the MI355X decode profile (Actions run 49545807663, TP4, DSpark, 128K),
per decode step on one rank, attributed by kernel order in the trace:

| Collective | Calls per step (C4 / C8 / C16) | Per call | Attributed to |
|---|---|---|---|
| Row-owned Lamport AR + norm | 120 | 9-20 us | target layers, 2 per layer; already fused |
| `iris_pull_allgather_columns` | 17 / 33 / 66 | 20.7 us | 64 of the 66 at C16 run back to back after the target LM head: the vocabulary-sharded logits gather, split into about 2-row chunks |
| RCCL `ncclDevKernel_Generic` | 0 / 13 / 13 | 34-47 us | one between each pair of DSpark draft layers (plus one 217 us gather at the draft LM head) |

Both large items are outside the 60 target layers, which the earlier profile
reading missed:

- **Logits gather chunking.** The profiled build's Iris producer window was
  1 MiB; a 200K-vocabulary BF16 logits row is 400 KB, so each gather launch
  moved two rows, and C16 (128 rows) took 64 launches, 1.37 ms per step.
  Upstream `main` already serves ordinary Iris collectives up to 16 MiB on
  CDNA4 TP4/TP8 (#4401), which makes it 41 rows per launch: 1 / 2 / 4 launches
  at C4 / C8 / C16. Expected saving 0.3 / 0.6 / 1.3 ms per step **from rebasing
  the MiniMax branches onto current main**, no code change. Verify on GPU.
- **DSpark draft all-reduces on RCCL.** The DFlash/DSpark draft layers have a
  prepared row-owned Lamport kernel, but `reduce_norm` only used it for norms
  that scale by `weight`. MiniMax's draft uses Gemma norms (`1 + weight`), so
  every draft boundary fell to an RCCL all-reduce plus a separate norm.
  Fixed on this branch (change 1).

## 3. Changes on this branch

| # | Change | Files | Models | Estimated gain | Checked |
|---|---|---|---|---|---|
| 1 | Gemma-norm DFlash/DSpark draft layers take the prepared Iris Lamport all-reduce + norm, with `1 + weight` as gamma | `models/dflash.py`, `models/dflash2.py` | MiniMax (DSpark), any Gemma-norm DFlash draft | 13 RCCL calls (34-47 us) become ~10-15 us Lamport launches, and 13 norm launches disappear: about 0.3-0.5 ms per step at C8/C16 | syntax, format |
| 2 | NextN (MTP) draft: `eh_proj`'s all-reduce folds into the decoder's fused input norm (zero residual), as the target does for its embedding | `models/deepseek_nextn.py` | GLM-5.3, DeepSeek, any NextN draft | 3 standalone all-reduces per step at MTP-3, about 30-60 us per step | syntax, format |
| 3 | MoE combine and the separate shared expert's add fold into the next fused all-reduce + norm (Lamport `MOE_COMBINE` + `HAS_SHARED`) | `layers/moe/block.py`, `layers/layernorm.py`, `models/minimax_m3.py` | MiniMax (GLM already defers via `SHARED_EXPERT_IN_ROUTED`) | 57 x (4.6 + 4.5) us = about 0.5 ms per step | gating unit test; kernel path shared with GLM/DeepSeek |

Numerics:

- Change 1 passes the BF16-rounded `1 + weight`, the same gamma the target's
  fused path already uses (`GemmaRMSNorm.forward_with_allreduce_fusion`). The
  unfused Gemma norm adds 1 in FP32, so draft outputs can differ in the last
  BF16 bit from the RCCL path. Draft acceptance, not target outputs, is
  affected.
- Change 2 replaces "all-reduce, then norm" with the fused kernel, the same
  trade the target embedding already makes; last-bit differences are possible
  in draft states.
- Change 3 is bitwise by construction against "combine, then `torch.add`" and
  is disabled where the CUDA deferred finalize (one rounding) would differ.

### Review findings and fixes

An independent review of changes 1 and 2 found, and this branch fixes:

- `GemmaRMSNorm._weight_loader` rebound `gemma_weight` to new storage on every
  load, so a captured graph (target fused path, and now the draft) kept
  reading the old buffer after a live weight update. It now updates in place,
  as `hyperconnection.py` already does.
- GLM-5.3's NextN (`GlmMoeDsaModelNextN`) overrides `forward`, so change 2 did
  not reach it. Both forwards now share `DeepseekModelNextN.project_input`.

Open, not fixed here:

- `gemma_weight` is `1 + weight` rounded to BF16. It differs from the FP32
  `1 + weight` of the unfused Gemma kernel by up to half a BF16 ulp per channel,
  a small systematic bias on the target's fused path today and on the draft
  after change 1. An FP32 gain buffer would remove it; the Lamport epilogue
  already widens the weight to FP32. Measure draft acceptance either way.
- `RMSNorm.forward_with_allreduce_fusion` normalizes the unreduced input if no
  fused kernel serves the call. Every caller relies on `should_fuse_input` /
  `should_fuse` to rule that out (the target embedding fold does too); change
  2 adds one more such caller. A hard failure there would be safer repo-wide.
- (Checked, not an issue.) The review flagged that `dflash2.py` might prepare
  its fused state without the attention/dense group check; it inherits
  `_prepare_fused_reduce_norm` from `dflash.py`, which has that check.

## 4. Row-owned Lamport kernel geometry (studied, not changed)

`LamportResidualRMSNorm` uses CHUNKS = 8 chunk workgroups of 16 waves plus one
normalizing workgroup per row. At width 6144 a chunk is 384 BF16 pairs, so
37.5% of each chunk workgroup's 1,024 lanes do work. Offline gfx950 builds of
the real kernel at four geometries (W=6144, TP4, with and without the MoE
combine) all compile with no spills or LDS:

| CHUNKS x warps | VGPRs | Chunk-lane use | Waves at 128 rows (TP4) |
|---|---|---|---|
| 8 x 16 (current) | 24 | 37.5% | 18,432 |
| 8 x 8 | 50 | 75% | 9,216 |
| 12 x 8 | 50 | 50% | 13,312 |
| 4 x 16 | 24 | 75% | 10,240 |

The owner workgroups spin until every peer's partial lands, so the kernel
assumes the workgroups it waits on are resident. Halving warps per workgroup
(8 x 8) halves the waves in flight and doubles lane use without changing any
reduction order (bitwise). It is the first geometry to sweep on GPU, together
with the 128-row residency check. I did not change it blind because a
residency mistake deadlocks rather than slows down.

## 5. Ranked actions (MiniMax and GLM)

| Rank | Action | Applies to | Est. gain per step | Evidence |
|---|---|---|---|---|
| 1 | Rebase MiniMax work on current main to pick up the 16 MiB Iris window | MiniMax (any model with a 100K+ vocab LM-head gather) | 0.3-1.3 ms | measured call counts + main's code |
| 2 | Validate change 1 (draft Lamport for Gemma norms) | MiniMax | 0.3-0.5 ms | measured RCCL calls |
| 3 | Validate change 3 (combine + shared add) | MiniMax | about 0.5 ms | measured launches |
| 4 | Sweep Lamport geometry (8 x 8 first) with a 128-row residency check | both | 0.1-0.5 ms (estimate) | compiled; lane arithmetic |
| 5 | One-shot (sentinel) Lamport for 8-16 rows after making it round to BF16 before the residual add | both, C1-C2 decode | 0.1-0.3 ms (model) | appendix P1 |
| 6 | Validate change 2 (MTP eh_proj fold) | GLM-5.3 | 30-60 us | collective count |
| 7 | Measure GLM-5.3 TP4 vs TP8 per-collective latency before choosing a width | GLM-5.3 | decides layout | no GLM AMD profile exists |
| 8 | FP8-payload one-shot for small rows behind `--allreduce-quantization` | both | up to 0.4-0.8 ms, not bitwise | appendix P4 |
| 9 | DSpark draft logits: keep them vocab-sharded under speculative sampling | MiniMax | about 0.25 ms at C16 | measured, see below |

The DSpark draft LM head gathers full-vocabulary logits with RCCL every step:
a 141 us head GEMM is followed by a 217 us `ncclDevKernel` and a 23 us
`torch.cat` (C16, about 49 MiB gathered). Under `--enable-speculative-sampling`
the drafter calls `require_full_vocab_logits()`, and a full-vocabulary result
never uses the Iris gather (`_gather_vocab_logits`, `words_per_logit = 0`).
The repository already has the cure for this: `keep_draft_logits_vocab_sharded`
samples each draft step on the rank's shard and records q per shard, but it
only engages when the sampling backend `verifies_vocab_shard_draft_probs()`;
the base and Triton backends return False (only Sonic implements it), and the
profiled MiniMax server uses `--sampling-backend triton`. Either serve with a
backend that verifies per-shard q, or add per-shard q verification to the
Triton backend. Not implemented here: it changes the sampling contract and
needs its own acceptance check.

Not recommended now: changing remote-store cache bits (`.wt` lowering on
gfx950 is unverified), XCD placement of collective workgroups (no data), and
porting the NVIDIA row-junction overlap (designed around NVLink multicast).

## 6. GLM-5.3 specifics

Base GLM-5.3 (hidden 6144, MLA + DSA, 256 experts top-8, 1 shared expert, MTP)
already runs both per-layer all-reduces through the fused Iris path and
already defers the MoE combine into it (`COMBINE_IN_ALLREDUCE` with the shared
expert inside the routed launch). Its remaining per-step collectives outside
the layers are the MTP draft's (`eh_proj`, fixed by change 2, plus two fused
layer all-reduces per draft step), the logits gather and the draft argmax
word-max. There is no measured GLM-5.3 decode profile on AMD in either
repository, so the communication share of a GLM step is unknown; item 7 is
the first thing to measure. Layer count (78) and vocabulary come from search
excerpts and are unverified.

GLM-5.3-Flash (hidden 4096, KDA + DSA hybrid, mHC, 288 experts) has its own
MTP head (`glm53_flash_nextn.py`) with a replicated `eh_proj` (`nn.Linear`),
so change 2 does not apply to it. Per draft step it runs a plain Iris
all-reduce for the vocabulary-parallel embedding (`embed_tokens`), then two
norm-fused all-reduces in the draft layer; at MTP-3 that is three unfused
embedding all-reduces per step. The embedding all-reduce cannot simply be
folded into the next norm like the target's, because `enorm` is applied to
the full embedding before `eh_proj`. A fused "all-reduce + RMSNorm without
residual" launch (the Lamport kernel with a zero residual, writing only
`norm_out`) would remove the separate norm launch there; estimated 10-20 us
per step. The target's 90 mHC post-reduces per step and their fusion with the
mHC post (PR #4573 did this for DeepSeek-V4.1) were not measured for GLM and
are the GLM-5.3-Flash item to profile first.

## 7. GPU validation plan

1. Rebased MiniMax build: count `iris_pull_allgather_columns` per step at
   C4/C8/C16 (expect 1/2/4) and confirm the step-time drop.
2. Change 1: no `ncclDevKernel` between DSpark draft layers in a profile; DSpark
   acceptance length within noise of baseline over 1,000+ requests.
3. Change 3: bitwise layer outputs vs baseline at 1-128 rows; 256 rows takes
   two Lamport windows.
4. Change 2: GLM-5.3 MTP acceptance within noise; one fewer all-reduce per
   draft step in the profile.
5. Lamport geometry sweep: (8,16), (8,8), (4,16), (12,8) at 8/32/64/128 rows,
   TP4 and TP8, widths 4096/6144; bitwise outputs; watch for hangs at 128 rows.
6. GLM-5.3: one decode profile at TP4 and TP8, C4/C16, MTP-3.
7. Gates: GSM8K at or above the repository thresholds for both models; no
   compilation after startup; zero ordinary-allocator bytes after release.
