# GPU validation plan

Everything on this branch is unmeasured on a GPU. This is the ordered list of
checks to run on MI355X before any change is proposed upstream, with the
acceptance criterion for each. Run them on one build; do not mix arms from
different images.

Method rules taken from the experiment ledger:

- Interleave A/B/A (baseline, candidate, baseline) and use at least 5 rounds;
  baseline drift on this workload is 1-3%, so a gain under 3% is not a result.
- Profiler runs add 3-6% overhead (Actions run 49545807663). Use them for
  kernel ratios, never for throughput claims.
- Use unprofiled fixed-wave throughput for the headline and a profile for the
  per-kernel breakdown, on the same image and checkpoint.

## 0. Settle the cross-rank stall question first (30 min)

Capture the decode profile twice more with the four-step window started at a
different point in the run (for example after 200 and after 600 decode
steps). If the 2-34 ms Lamport launches at layers 1-5 reappear in steady
state, they dominate every other item and the plan changes. If they vanish, the
step-time arithmetic in the [profile analysis](02-decode-profile-analysis.md)
is confirmed. Acceptance: a written yes or no.

## 1. Block Top-K (change A)

1. `pytest tokenspeed-kernel/test/ops/test_msa_block_topk.py` must pass with
   exact equality.
2. Time `_msa_block_topk_kernel` against `_dsa_logits_topk_kernel` at rows
   32, 64, 128 and context 8K, 128K, 1M (score width 8192): graph replay,
   rotating buffers. Acceptance: at least 2x faster at every point, bitwise
   equal output. If it is not faster, delete the dispatch branch in
   `minimax_indexer` and keep the kernel out of the tree.
3. Greedy 64-token generation on a fixed prompt must match the baseline.

## 2. Scorer page prefetch (change B)

1. `tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_nvfp4_indexer.py`
   and `test_gluon_msa_mxfp4_indexer.py` pass.
2. Scorer timing at 8K and 128K, batch 1, 4, 16. Acceptance: not slower than
   baseline at any point. A gain under 3% means drop it rather than keep code
   with no measured value.

## 3. Shared add in the all-reduce norm (change C)

1. A MiniMax block test: `forward_deferred_combine(...).finalize()` equals
   `block(...)` bitwise (the DeepSeek test does this for the routed-launch
   shared expert; add the separate-shared-expert case).
2. With `--enable-allreduce-fusion` on TP4, compare layer outputs against the
   baseline for 1, 8, 32, 64 and 128 rows. Acceptance: bitwise equal.
3. Check that a 256-row batch (C32) still takes the old path and is unchanged.
4. Release/resume: the change adds no persistent allocation, but the block
   forks a stream in `forward_deferred_combine`; run the existing
   memory-release regression through the MiniMax path once.
5. Throughput: unprofiled fixed-wave C4/C8/C16. Expected 1.3-3%.

## 4. Re-sweep the MiniMax MXFP8 decode tiles on the current kernel (candidate D)

The tuning branches' tables were measured on the previous kernel generation.
On the current base:

1. Add the shapes (2560x6144, 6144x2048, 1536x6144, 6144x768) at M=32, 64, 128
   and 256 to the GEMM benchmark, with at least 512 MiB of rotating weights.
2. Start from the ported table (15 entries, all statically valid) and the
   heuristic; sweep BLOCK_M/N/K, warps, buffers and split-K. Record programs
   per CU count; shapes at 160-192 programs leave 25-38% of CUs idle.
3. Acceptance: adopt a tile only where it beats the heuristic by at least 5% at
   that bucket, in graph replay. The M=128 bucket matters most (C16).
4. End-to-end A/B/A at C16.

## 5. Count distinct routed experts per layer

Log `routing.num_groups` (`mxfp4_gemm.py`, the device-side distinct-expert
count) on real C4/C8/C16 batches at 128K. This decides whether MoE stages 1
and 2 (6.7 ms of a 31 ms step at C16) are near their bandwidth limit or have
headroom. Acceptance: a table of distinct experts per layer per batch size and
the implied GB/s of each stage.

## 6. Measure physical index-page sharing

From the block tables of a real C16 run, count distinct physical pages per
layer against total pages scored. If requests share most pages (the workload
has a 99.9% prefix hit), the index scorer reads each shared page once per
request when once per layer would do, and candidate F's upper bound becomes
large. Acceptance: a single ratio, distinct / total.

## 7. Then, in order of the table in [kernel findings](03-kernel-findings.md)

E (sparse decode row batching), F, G, H, I, K. Implement one at a time with its
own A/B/A, never as a combined change, so a regression is attributable.

## Regression gates for the whole branch

- GSM8K full run at TP4 stays at or above 95% (the repository gate; the
  baseline in the PRs is 96.9%).
- No new Triton compilation after startup (`TOKENSPEED_JIT_COMPILE_CHECK=error`).
- Zero ordinary-allocator bytes after memory release.
