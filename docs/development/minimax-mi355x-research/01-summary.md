# Summary and action list

## Scope and honesty about evidence

This study used no MI350X/MI355X. It rests on one real decode profile
(Actions run 49545807663, TP4, 128K context, C4/C8/C16, DSpark), the kernel
benchmark runs and serving results in the fork's Actions history, the open
PRs #4803, #4806 and #4304, and the repository source. Code was checked by
compiling for gfx950 offline and by running kernels in the Triton CPU
interpreter. No change here has a GPU measurement, and the expected gains are
estimates with stated arithmetic. The model dimensions I could use are
provisional (the published config could not be fetched directly).

## What the data says

1. **The decode step is about 18 / 23 / 31 ms at C4 / C8 / C16 and is almost
   fully busy.** Per-rank kernel sums match the measured wall step time, so
   there is no scheduling slack to recover.
2. **The earlier headline ("Lamport all-reduce is 45% of decode") is a profiler
   artifact.** Six 2-34 ms launches per rank sit at the start of each forward;
   steady Lamport cost is 7-8% of a step. See
   [profile analysis](02-decode-profile-analysis.md). This redirects effort
   away from the all-reduce kernel.
3. **Launch overhead is a first-order cost.** About 2,000 kernels run per rank
   per step; 56-63% of them take 7 us or less and account for 16-31% of the
   step. Examples: the four 4.5 us quantizers per layer, the 19.4 us Top-K, and
   two small PyTorch elementwise launches per MoE layer.
4. **The four MXFP8 GEMMs are the largest block (16-19% of a step) and the
   profiled build ran tuned tiles at C4 and C8 but the untuned heuristic at
   C16.** The tiles measured for 128 rows exist on the tuning branches and are
   not in the PR #4806 base.
5. **Index scoring + Top-K + sparse attention (with its merge) is 20-22% of a step** and the
   index-cache work in #4803/#4806 targets the scorer. The scorer runs at about
   2.4 TB/s against a 5.5 TB/s streaming rate; the Top-K is pure latency.

## What this branch changes (all unmeasured on GPU)

| | Change | Where | Estimated gain per step | Checked how |
|---|---|---|---|---|
| A | Top-K over visible blocks only (one wave, exact same output as the row Top-K) | `msa/_triton/topk.py`, `msa/_triton/indexer.py` | 0.7-1.0 ms (4-5% at C4, 2-3% at C16) | Interpreter: identical on 40 cases; offline gfx950 compile |
| B | Next-page prefetch in both Gluon scorers | `ops/gfx950/attention/msa/{indexer,mxfp4}.py` | small, at most a few % of the scorer | Offline gfx950 ISA |
| C | MoE combine and shared-expert add folded into the next all-reduce norm | `moe/block.py`, `layernorm.py`, `minimax_m3.py` | 0.4-0.5 ms (1.3-3%) | Gating unit test; kernel path shared with DeepSeek |

Together A and C are the estimate of roughly 1.1-1.5 ms per step, about 3-8%
depending on concurrency (about 6-8% at C4, 3.5-5% at C16), if the estimates
hold. B is expected to be marginal.

## Ranked action list

Each row says what to do, the evidence level and what decides it.

| Priority | Action | Estimated value | Decided by |
|---|---|---|---|
| 0 | Re-capture the decode profile at two other points in a run to confirm the Lamport stalls are a capture artifact | Could dominate everything if wrong | Validation step 0 |
| 1 | Re-sweep the MiniMax MXFP8 decode tiles on the current kernel, starting from the ported table; M=128 first | Up to 20% on three GEMMs at M=128 (kernel-level, measured on the older kernel); GEMMs are 6.0 ms of 31 ms at C16 | Validation step 4 |
| 2 | Validate changes A, B and C on GPU (bitwise where claimed) | 1.1-1.5 ms per step | Validation steps 1-3 |
| 3 | Sparse decode: batch the 8 speculative rows per program | 0.3-1.1 ms at C16 | Candidate E |
| 4 | Fuse quantizers into producers (QKV and shared gate/up via the all-reduce norm epilogue) | 0.3-0.5 ms | Candidate G |
| 5 | Router: remove the FP32 cast and the hipBLASLt GEMM | 0.3-0.7 ms | Candidate I |
| 6 | Scorer: wider loads; check physical index-page sharing across requests | 0.4-1.4 ms at C16 | Validation step 6, candidate F |
| 7 | Count distinct routed experts per layer to decide whether MoE stages 1-2 have headroom | Unknown; 6.7 ms of 31 ms at C16 | Validation step 5 |
| 8 | Fuse the shared-expert gate/up with SwiGLU-OAI and the following quantize | 0.4 ms | Candidate H |

## What not to spend time on

- Lamport kernel tuning (steady 7-8%, and the 45% reading was wrong).
- Another Gluon scorer prefetch, packed-conversion or direct-8 variant: the
  ledger records each as a regression of 23-77%.
- The native E2M1 query path for the index (PR #4806's experimental MXFP4):
  its 1.24-1.35x synthetic speedup comes with top-16 overlap of 0.81-0.88 and no
  accuracy gate yet; that decision belongs to the PR's pending model-level
  accuracy run, not to this study.
- Using profiled runs for throughput numbers (3-6% overhead measured).

## Notes on the PRs

- #4806's own caveat stands: its final review-fix commits have not been
  GPU-tested. This branch is built on its head (`4540421a`), so any GPU run of
  this branch also exercises those commits.
- Changes A and B touch the NVFP4 path that #4803 owns. If #4803 merges first,
  rebase; the page-prefetch edit is three lines in the scorer loop.
- AGENTS.md rules observed: absolute imports, no AI co-author trailers,
  `assert_no_triton_compile` coverage for the new kernel, int32 offset review
  (the Top-K offsets are `row * stride` in int64; column offsets stay int32
  within a row), and no new persistent allocations.
