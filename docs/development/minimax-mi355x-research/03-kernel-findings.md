# Kernel findings

Evidence level used throughout: **measured** (in the Actions profile or logs),
**compiled** (checked in generated gfx950 ISA, built offline with stock Triton
3.9 as a stand-in for the vendor package), **interpreted** (run in the Triton
CPU interpreter against the repository's own reference kernel), **estimated**
(arithmetic from measured numbers). Nothing here is a GPU measurement of the
changed code.

## Implemented on this branch

### A. Visible-block Top-K for decode (`msa/_triton/topk.py`)

**Evidence for the problem (measured).** `_dsa_logits_topk_kernel` takes
19.4-19.5 us per layer at C4, C8 and C16, 1.16 ms per step, 3.7-6.4% of a step.
Work does not explain it: 32 to 128 rows of 1,024 live FP32 scores is
0.13-0.52 MB.

**Cause (source).** `minimax_indexer` passes the whole score buffer to the
general row Top-K with `seq_lens=None`. The buffer is as wide as the page
table: 8,192 columns at `--max-model-len 1048576`, of which a 128K context
uses 1,024. The row kernel sorts the padded width in four 2,048-column tiles
(bitonic merge, top-k and sort per tile, `num_warps=8`), so it processes 8x
more columns than exist. Offline compilation shows 39 barriers.

**Change.** A one-wave kernel per score row that walks only the request's
visible blocks. It keeps the best `topk` packed keys, taking the best
remaining key of each 1,024-column tile into the slot of the weakest kept key
(at most `topk` replacements per tile). The key is the existing
`(ordered FP32 value << 32) | descending column` pair, so ties resolve to the
lower column, output is descending, and unselectable slots are `-1`. It
compiles with zero barriers, zero LDS, 67 VGPRs.

**Verification.** Interpreted: identical output to `_topk_with_padding` on 40
cases covering ties (values rounded to halves), `-inf` holes inside the
visible range (causal masking of speculative rows plus random holes), forced
`+inf` leading and trailing blocks, requests shorter than `topk`, an empty
request, a one-token request, `topk` of 16 and 32, and a 1M-token score width.
A GPU test (`test/ops/test_msa_block_topk.py`) repeats these and adds a
no-recompile check across changing batch shapes.

**Expected gain (estimated).** The first tile fills 16 slots, so the loop runs
at least 16 rounds of three wave reductions; I estimate 3-8 us per layer, a
saving of 11-16 us x 60 layers = 0.7-1.0 ms per step: 4-5% at C4, 2-3% at C16.
The wide uncertainty is the point of the GPU check, not an invitation to
quote the number.

**Risk.** The path applies to decode only and only when `topk` is a power of
two up to 32 (MiniMax uses 16). Everything else, including prefill, still goes
through the row Top-K. A `NaN` score orders as the row kernel orders it (same
key transform). If the first GPU run is slower than the old kernel the
fallback is deleting the dispatch branch in `minimax_indexer`; nothing else
depends on it.

### B. Next-page prefetch in both Gluon index scorers

**Evidence (compiled).** Each scorer program walks 2-16 blocks. In the ISA of
the existing loops, every iteration begins `global_load_dword` (page id)
`s_waitcnt vmcnt(0)` and only then issues the key loads. The change loads the
next block's page id one iteration ahead (the last block re-reads its own
entry, so no table entry past the visible blocks is touched). After the
change the loop head no longer waits on a dependent load and the wait before
the MFMA is `vmcnt(1)`. Instruction mix, VGPR and LDS counts are unchanged
for the MXFP4 scorer (71 vs 70 VGPRs).

**Expected gain (estimated).** Small: it removes one memory round trip per
block, and the scorer is limited mainly by bytes. I would not expect more
than a few percent of the scorer's 1.5-3.8 ms per step. Treat it as a free
cleanup to keep or drop on measurement.

**What I tried and dropped.** Two attempts to widen the NVFP4 scorer's packed
key loads, both checked in the gfx950 ISA and both reverted because the
instruction mix did not change (32 two-byte `global_load_ushort` per block
remain):

- `gl.multiple_of(stride_row, 8)` on the runtime row stride.
- Making the 72-byte row stride a compile-time constant.

Neither moved the load width, so alignment is not what limits it; the
`BlockedLayout([1, 4], [4, 16], ...)` used for the key tile is. Wider loads
need a different tile layout (candidate F below). Prior Gluon layout, packing
and prefetch experiments in the ledger were net negative, so this is not a
quick edit.

### C. MoE combine and shared-expert add folded into the next all-reduce norm

**Evidence (measured, source).** Every MoE layer runs the A4W4 combine kernel
(4.6 us) and then a `torch.add` of the shared expert (4.5 us), because the
deferred finalize that would fold both into the next all-reduce + norm was
wired only for models whose shared expert runs inside the routed launch
(DeepSeek V3, GLM-5.3-Flash). MiniMax's shared expert is a separate MXFP8
MLP. Per step, 57 MoE layers x 9.1 us = 0.52 ms.

**Change.** `MoEBlockFusion.SHARED_ADD_IN_ALLREDUCE`: a block with a separate
shared expert returns `DeferredMoECombine` with the shared rows attached, and
the Lamport all-reduce kernel, which already supports `MOE_COMBINE` with
`HAS_SHARED`, finalizes the routes and adds those rows as it reads them.
`GemmaRMSNorm` gets the same `forward_with_moe_combine_allreduce_fusion` as
`RMSNorm`, passing `1 + weight` as gamma. `MiniMaxM3DecoderLayer` defers the
combine under the same predicate as DeepSeek's.

**Why it should be bitwise.** The kernel rounds the slot-order FP32 sum to
BF16 and then adds the shared row in FP32 with one more rounding: the
arithmetic of the combine followed by `torch.add(bf16, bf16)`. Partials are
formed before the all-reduce, exactly as before.

**Expected gain (estimated).** About 0.4-0.5 ms per step after the extra rows
the Lamport chunk workgroups read (about 1.4 us of traffic at C16): 2-3% at
C4, 1.3-1.6% at C16.

**Found in review and fixed.** An independent read of the diff found that
on the CUDA-finalize path, which adds a shared row in FP32 and rounds once,
the all-reduce's round-then-add differs by one BF16 rounding. The block now
defers a separate shared expert only when `forward` would use the separate
combine and `torch.add` (`MoEBlock.separate_shared_add_matches`); the AMD
gluon experts do. The same review made the block Top-K defer to the row
Top-K's radix path for score widths of 32,768 and up, which it was not
checked against.

**Conditions and risks.**

- Applies only where `should_fuse` is true (decode rows within
  `--comm-fusion-max-num-tokens`, all-reduce fusion enabled, TP4/TP8 on
  gfx950). Prefill keeps the old path.
- The Lamport kernel takes at most 128 rows per launch, and
  `fused_moe_combine` loops over 128-row windows up to
  `--comm-fusion-max-num-tokens` (default 2048). C16 x 8 query rows is one
  launch; C32 (256 rows) is two. Larger batches fall back to the unfused
  path exactly as before.
- The unit test checks the gating only. The fused kernel's equality with the
  separate kernels is covered by DeepSeek's existing deferred-combine tests;
  MiniMax's own bitwise check is the first item in the GPU plan.

## Tried and not shipped

### D. Port the user's measured MXFP8 decode tiles to this base

The branches `minimax-amd-gemm-m64-m128-probe` (commit 5261ee1f) and
`minimax-mi355x-host-gemm-review` (8a0bde0a) carry tile tables measured on
MI355X for the four MiniMax projections (qkv+index 2560x6144, attention output
6144x2048, shared gate/up 1536x6144, shared down 6144x768) at M=32/64/128/256,
with kernel-level gains of 11-20% on three of them at M=128. The base of this
branch (PR #4806's head) has none of them: its `_choose_config` falls to
`_heuristic_config`, which yields 160-192 programs for these shapes, 62-75%
of 256 CUs.

One consequence for reading the profile: the profiled branch
(`minimax-mi355x-decode-wait-probe`) has the UE8M0 table with M buckets 32, 64
and 256 only. C4, C8 and C16 correspond to M = 32, 64 and 128 rows, so the C4
and C8 GEMMs in the profile ran tuned tiles while **C16 ran the untuned
heuristic**. That is consistent with the per-call mean jumping from 11.3 us
(C4) and 14.0 us (C8) to 22.7 us (C16), and it means the 128-row entries
qualified later in 8a0bde0a are aimed at exactly the concurrency where the
GEMMs are most expensive (6.0 ms of a 31 ms step).

I ported the table and routed `_choose_config` through it, then reverted. The
base's kernel is a newer generation than the one those tiles were measured on:
it applies E8M0 scales with the hardware scaled FP8 MFMA, while the tuning
branch's kernel runs a BF16 MFMA per 32-value group. A tile that is best for
one instruction mix is not guaranteed best for the other, and shipping
unverified tiles on the new kernel could regress the four largest launches in
a layer. All 15 tile entries pass the kernel's static preconditions
(`BLOCK_K % 128`, `K_TILES % SPLIT_K`, `TILES_PER_SPLIT >= NUM_BUFFERS-1`) and
fit LDS (33-74 KB estimated of 160 KB), so they are valid starting points for
a re-sweep (item 3 in the validation plan), not final answers. This is the
largest GEMM opportunity: the four GEMMs are 3.0-6.0 ms per step (16-19%).

## Candidates not implemented (ranked)

Each needs a GPU check before it is worth code. Gains are estimated per step.

| # | Candidate | Where | Est. gain per step | Confidence | Why not done here |
|---|---|---|---|---|---|
| E | Sparse decode: batch the 8 speculative rows of a request into one program so each selected block's K/V is loaded once instead of 8 times; fold the FP8 descales into the softmax scale and the final accumulator | `msa/triton.py` `_sparse_decode_kernel` | 0.3-1.1 ms at C16 (kernel 28.7 us, measured marginal rate about 2.9 TB/s, about 35% of peak) | Medium | Different per-row block lists need a union with per-row masks; a rewrite of a kernel shared with NVIDIA; descale folding changes rounding order |
| F | NVFP4 scorer: wider key loads (16 B per lane), and if concurrent requests share physical index pages, read each shared page once | `ops/gfx950/attention/msa/indexer.py` | 0.4-1.4 ms at C16 (kernel 64 us for 151 MB, about 2.4 TB/s) | Low to medium | Needs a new load layout (previous prefetch/packing experiments were net negative, see the ledger); page sharing is unmeasured |
| G | Fuse the four MXFP8 activation quantizers (4.5 us each) into producers: the Lamport norm epilogue for the QKV and shared gate/up inputs, the sparse-decode merge for o_proj | `iris/residual_rmsnorm.py`, `fp8.py` | 0.3-0.5 ms (QKV and gate/up only) | Medium | The existing Lamport FP8 epilogue is per-128 FP32-scale, not the per-32 UE8M0 format the GEMM consumes; bitwise equality with the standalone quantizer needs a GPU check |
| H | Shared-expert gate/up + SwiGLU-OAI + quantize in one launch | `gemm/mxfp8/decode.py` | 0.4 ms | Medium | The existing fused epilogue implements `silu(gate) * up`, not SwiGLU-OAI (`gate * sigmoid(alpha * gate) * (up + 1)` with a clamp); needs a new epilogue and bitwise validation |
| I | Router: drop the BF16-to-FP32 cast (4.7 us) and replace the hipBLASLt GEMM (14-16 us) with a small kernel that reads BF16 and accumulates in FP32 | `minimax_m3.py:200` | 0.3-0.7 ms | High for the cast (exact), low for the GEMM | The cast removal needs the GEMM replacement first; both are new kernels |
| J | Merge kernel: one wave instead of four; fold into sparse decode | `msa/triton.py` | 0.1-0.3 ms | Low | Small and shared with NVIDIA |
| K | Store the index key inside the index norm/RoPE prologue launch, and merge the two prologue launches | `prologue/` | 0.4-0.5 ms (7-8 us per layer) | Medium | Touches kernels shared by every attention model |
| L | Cross-rank skew at the first all-reduce of a forward | scheduler / launch | unknown | Unknown | See the next section; first measure whether it exists outside profiling |

## What the profile says is *not* worth doing

- **Lamport kernel tuning.** Its steady mean is 9-12 us at C4 and 19-20 us at
  C16 (7-8% of a step). The "45%" in the summary file is the profiler-window
  stall described in the [profile analysis](02-decode-profile-analysis.md).
- **MoE stages 1 and 2 tile work, before measuring routing skew.** My roofline
  arithmetic cannot reproduce the measured stage times with uniform routing
  at these token counts (it would need above 8 TB/s), so either routing is
  heavily skewed or my provisional model dimensions are off. Logging the number
  of distinct routed experts per layer on a real C4/C8/C16 trace decides this
  and is item 6 in the GPU plan. Until then there is no evidence these kernels
  are far from their bandwidth limit.
- **Re-trying prefetch, packed conversion or direct-8 layouts in the scorer.**
  The ledger records each as a regression (-23% to -77%).

## Open question: cross-rank skew

Every rank in the profile shows Lamport stalls of 2-34 ms at layers 1-5 of each
forward, different on each rank. If they also occur outside a profiler window
they would be the largest single item in a step (tens of ms per forward at C16),
dwarfing everything above. The step-time arithmetic says they do not
(unprofiled throughput matches the steady-state sum), but that is an
inference. The cheap decisive experiment is in the validation plan.
