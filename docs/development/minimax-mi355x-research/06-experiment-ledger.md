> **Correction (see [profile analysis](02-decode-profile-analysis.md)).** Section 5 item 1 and section 1.12 treat `iris_lamport_residual_rmsnorm` as 45% of decode kernel time. That figure is dominated by 2-34 ms launches at the start of each forward that are not part of steady decode; the steady cost is 7-8% of a step. Do not prioritize Lamport kernel work from this ledger. All other entries are unchanged.

# MiniMax M3.1 Flash on MI355X: experiment ledger

Source: GitHub Actions runs in ajith-sirra-amd/tokenspeed (300 runs, Dec 3 to Dec 17, 2026), branches minimax-*, and the branch histories. Artifacts and logs were pulled to /c/work/art (logs/, arts_theme/, agg_out.txt, bench_rows.jsonl). Nothing was run on GPUs. Numbers are read from logs and artifacts; "n/a" means the value was not in the data I could reach.

Caveats that matter for reading the numbers:
- Two different benchmark shapes are mixed in the run history. "Fixed wave" (fixed_wave_output_tokens_per_second, 132096 input / 1024 output, fully warmed prefix, unprofiled, through forward reload) is used for the GEMM128, metadata-cache and decode-wait A/B. The "8K-1K / 64K" serving benchmark (AgentX-like client, 70% shared prefix) and the "fully-warm-decode 128K" workload are used in index-perf.
- Speculative mode differs. DSpark (synthetic acceptance 4.04 or 2.88) vs target-only (no `--speculative-algorithm`). Target-only and DSpark numbers must not be compared directly.
- Many of the 64-concurrency / 32-concurrency serving runs were run with the decode-tune branches but **not** on the same MoE backend as the Quark FP4 runs (aiter_mxfp8 vs gluon). See per-row notes.
- Proton / profiler runs add overhead (decode-wait A/B: proton is about -4% and cpu_proton about -6% vs idle at C4-C16). Do not use profiled runs for throughput.
- Accuracy gate: GSM8K 1319 q, threshold 0.95 (qualify script). Most index-perf accuracy runs were 96.7% to 97.1%.

---

## 0. Timeline in one paragraph

Dec 3 to 7: CI bring-up (MI350X/MI355X), DSpark decode, Proton profiling, FP8 KV and host-cache/AgentX admission work; most of the 300 runs are infra failures (GitHub DNS, runner GPU admission, missing refs, workflow path bugs). Dec 8 to 10: decode GEMM tuning (aiter_mxfp8, 64-row UE8M0 projections), decode-tuned branches, 8K-1K sweep at C8/C16/C32/C64. Dec 10: M64/M128 GEMM probe and gemm64 serving. Dec 11 to 14: packed NVFP4 index cache, FP4 index probes (decode-tune, vector, partition, unpack, load), native FP4 experts (Quark MXFP4), AgentX C16 with NVFP4 index. Dec 15: Gluon NVFP4 index scorer probes (wave occupancy, layout, prefetch, packed conversion), FP8 quant tile probe, metadata/prep register cache, decode-wait profiler A/B, SA C16 / HIP queues, M128 serving A/B. Dec 17: MI350X/MI355X index-perf (NVFP4 scorer PR #4803/#4806 validation), prefill split, native FP4 integration checks.

---

## 1. Chronological experiment ledger

Verdict key: KEPT (merged into the working candidate or the PR), REJECTED (measured worse or wrong), INCONCLUSIVE (not enough measurement or blocked), PARTIAL (positive in a sub-regime, not generalized).

### 1.1 Decode GEMM tuning and combined decode (Dec 7 to 8)

| Date | Run ID(s) | Branch | Hypothesis | Change | Result | Verdict / why |
|---|---|---|---|---|---|---|
| Dec 7 | 47811325982, 47810999488 (checks), 47819591300 (sweep) | minimax-amd-gemm | MXFP8 projection tile sweep improves decode GEMM | Tile sweep for native MXFP8 decode (be3a4238, 747ebae9) | Tile sweep run passed; no throughput claim in log | PARTIAL: tiles selected later (see 1.3); the sweep itself is not a serving result |
| Dec 7 | 47821475961, 47825311307 | minimax-amd-gemm-selected, minimax-amd-gemm-validation | Selected tiles pass Gluon MXFP8 decode test | gemm_check test | Failure: 47825311307 `assert ordinary_bytes == 0` (79691776 bytes); 47821475961 pytest failure | REJECTED for that tile set: test found ordinary (non-tuned) copies in the path; fixed later in gemm-fp8-ready |
| Dec 7 | 47829597668 | minimax-amd-gemm-lifecycle | Memory release for GEMM validation | Lifecycle checks | Passed | KEPT as infra (validation only) |
| Dec 8 | 48047695970 | minimax-amd-decode-benchmark | Decode kernels (combined) at 8K-1K C8, C64 | Combined GEMM tiles + index work distribution (5bfe7b68, 63a7c417) | C8: 1141.2 tok/s (TPOT 6.72 ms); C64: 2406.2 tok/s (TPOT 24.8 ms) | KEPT as the decode baseline-plus-combined candidate (see 2.1) |
| Dec 8 | 48095740496, 48114744238 (baseline) vs 48101886209, 48108562295 (tuned) | minimax-mi355x-decode-baseline vs minimax-mi355x-decode-benchmark | Matched A/B: untuned decode kernels vs tuned | 75c46267 pins untuned kernels; df033f2f enables matched bench | C8 (DSpark, 8K-1K): baseline 1095.6 / 1063.3 tok/s (TPOT 6.96 / 7.10); tuned 1218.8 / 1230.1 tok/s (TPOT 6.31 / 6.18). Gain +11.3% to +15.7% | KEPT (tuned). Largest measured decode win in the early phase |

### 1.2 Decode benchmark at C32/C64 (Dec 8 to 10)

| Date | Run | Branch | Config | Result | Verdict |
|---|---|---|---|---|---|
| Dec 10 | 48491290124 (base), 48508607924 (base) | minimax-mi355x-decode-baseline | target-only (no DSpark), C32, 8K-1K | 1494.2 / 1495.2 tok/s, TPOT 18.82 / 18.8 ms, TTFT ~2601 ms | reference |
| Dec 10 | 48495240379, 48504167078, 48519488638, 48538122339 | minimax-mi355x-decode-benchmark (tuned) | target-only C32 | 1629.8 / 1642.1 / 1632.1 / 1637.8 tok/s; TPOT 17.03 / 16.9 / 17.01 / 16.94 | KEPT: +9.1% to +9.9% over baseline at C32 (1494.2 to 1642.1) |
| Dec 10 | 48524168578, 48533338574 | minimax-mi355x-gemm64-serving | "GEMM64" 64-row decode tile, target-only C32 | 1636.4 / 1635.8 tok/s; TPOT 16.96 / 16.97 | KEPT with tuned (same level as decode-benchmark; no extra win over tuned at C32) |
| Dec 10 | 48549137592 | minimax-mi355x-gemm64-dspark | GEMM64 with DSpark, C32 | 2141.4 tok/s; TPOT 14.16; TTFT 403.8 ms | KEPT: DSpark C32 is the best serving number on this path (see 2.2) |

Failures in the Dec 10 window: 48579107848 (agentic, `ValueError` raised in agentx replay) and 48591787169 (`agentx-client-fix`, same class); root cause = AgentX client worker cache not initialized (fixed in 55fee463); 48558005984 cancelled.

### 1.3 M64 / M128 GEMM probe (Dec 10 and Dec 15)

| Date | Run | Branch | Hypothesis | Result | Verdict |
|---|---|---|---|---|---|
| Dec 10 | 48518664579, 48519135724 | minimax-amd-gemm-m64-m128-probe | Better tile for M=64 decode projections (qkv_index 64 x 2560 x 6144) | Probe passed; base median ~25 us, alternatives ~77 us in the printed rows | PARTIAL: the M64 tune is validated (5261ee1f, "Tune MiniMax 64-row UE8M0 decode projections") |
| Dec 15 | 49561260441 | minimax-mi355x-host-gemm-review | M128 MXFP8 projection tile qualification (gemm_tune TP4, 8a0bde0a) | Selected tiles per projection (isolated graph timing): qkv_index M128 31.66 -> 25.47 us (-19.5%); attention_output M128 20.64 -> 18.37 us (-11.0%); shared_gate_up M128 19.83 -> 16.90 us (-14.8%); shared_down M128 unchanged (9.15 us); M64 entries unchanged (base chosen) | KEPT as a projection-level win; not yet proven end-to-end (see 1.4) |

### 1.4 M128 serving A/B (Dec 15, fixed-wave long-context TP4, 132096 in / 1024 out, 5 rounds)

Three independent runs (49571615213, 49583918073, and the metadata-cache run 49576590959 which reuses the same harness). Values are median fixed-wave output tok/s over 5 rounds.

| Run | Arm | C4 | C8 | C16 |
|---|---|---|---|---|
| 49571615213 | baseline_before | 927.3 | 1476.7 | 2086.0 |
| 49571615213 | candidate (M128 tiles) | 938.5 (+1.2%) | 1488.5 (+0.8%) | 2131.1 (+2.2%) |
| 49571615213 | baseline_after | 927.3 | 1488.7 | 2061.9 |
| 49583918073 (rerun) | baseline_before | 938.1 | 1484.8 | 2053.6 |
| 49583918073 (rerun) | candidate | 929.2 (-1.0%) | 1508.9 (+1.6%) | 2161.3 (+5.2%) |
| 49583918073 (rerun) | baseline_after | 920.2 | 1505.6 | 2068.0 |

Verdict: INCONCLUSIVE to small positive. C16 gain is +2.2% to +5.2% across the two reruns, but C4 is noise (-1.0% to +1.2%) and the baseline_before vs baseline_after drift is about 1% to 2% (and up to 3% at C16 on the first run). The reported run-level gains are real but within the drift band. Next step needs more rounds or an interleaved A/B/A with a larger sample.

Failures in this group: 49562522306, 49565190943 (`sa_c16`/gluon server settings, subprocess error); 49583918073 and 49571615213 were the passing reruns.

### 1.5 Prep / metadata register cache (Dec 15, run 49576590959, branch minimax-mi355x-prep-register-cache, commit baa866ed)

Hypothesis: reuse unchanged prep-tape register uploads (padding registers) instead of re-uploading every step, cutting per-step host work at long-context decode.

Change: baa866ed "perf(metadata): reuse unchanged prep-tape register uploads"; test wiring in e939b7b8, e14f6d51.

Result (fixed-wave, TP4, 132096/1024, 5 rounds, median tok/s):

| Arm | C4 | C8 | C16 |
|---|---|---|---|
| baseline_before | 930.3 | 1509.7 | 2067.5 |
| candidate | 949.0 (+2.0%) | 1526.1 (+1.1%) | 2075.3 (+0.4%) |
| baseline_after | 938.9 | 1503.1 | 2062.3 |

Verdict: PARTIAL / small. Gain is inside the drift band at C8 and C16 (+0.4% and +1.1%); C4 +2.0% is the only clear-ish point and noisy (baseline_after ranged 908.8 to 940.8). Prep-register cache status: passed 16/16 suite tests. Not a throughput win worth keeping on its own.

### 1.6 FP8 quantization tile tuning (Dec 15, run 49551642043, branch minimax-mi355x-gluon-quant-tiles, e06323de)

Hypothesis: smaller group-32 quant tiles (groups_per_cta / warps) reduce occupancy loss for MiniMax projection inputs (rows 1, 8, 32; K 6144).

Result (single-GPU graph timing, 24 cases, median latency reduction vs baseline):
- groups_per_cta 128, warps 4: mean +4.4% (range -4.0 to +8.1)
- groups_per_cta 64, warps 2: mean +3.8% (range -3.8 to +9.7)
- groups_per_cta 64, warps 4: mean +3.2%
- groups_per_cta 32, warps 1 or 2: mean +2.5%
- groups_per_cta 16, warps 1: mean -4.2% (worst case -40.8%)
- groups_per_cta 256, warps 4: 0.0% (baseline)

Verdict: REJECTED as a default change; the sign flips across shapes (rows=1 regresses at 16/1 by -1.3%; rows=32 improves ~+5.5%). Effect is about 2 to 4% of a kernel that is about 1 to 2 us, so it is below the GPU-to-serving noise floor. "No runtime selection" per the scope note: the probe did not wire any selector.

### 1.7 Gluon NVFP4 index scorer (Dec 15, branch minimax-mi355x-gluon-index-score / gluon-index-serving; probes 49515520209, 49557695119, 49534250062; commit 918327f3 / 4fd3c342)

Hypothesis: a Gluon (native MFMA) NVFP4 index decode scorer is faster than the portable Triton scorer. Isolated graph timing, 5 rounds, >= 512 MB rotating caches.

Results (median ms; latency change vs portable scorer):

| Context | Batch | Portable | Gluon best (chunks) | Change |
|---|---|---|---|---|
| 8K | 1 | 0.0054 | 0.0042 (64/128/256) | +22.7% |
| 8K | 16 | 0.0122 | 0.0076 (64/128) | +37.5% |
| 128K | 1 | 0.0509 | 0.0113 (256) | +77.7% |
| 128K | 8 | 0.0750 | 0.0366 (256) | +51.3% |
| 128K | 16 | 0.1420 | 0.0676 (256) | +52.4% |

Verdict: KEPT for the decode scorer (4fd3c342 enables native Gluon NVFP4 index scoring for serving validation). Gains are large (+23% to +78%) and monotonic with context. Caveat: this is isolated kernel timing; serving effect was tested by 49519725362 (agentic C16, see 1.8), not directly.

Prefill scorer (49534250062, 534 prefill probe): Gluon prefill was **slower** than portable in all cases (-21% to -63%); REJECTED for prefill (kept portable prefill, which fits with partitioned prefill in 1.10).

Direct-vs-baseline variants (49557695119): `baseline8`, `direct8` (8-wide query) were slower (-7% to -62%); `direct` (256 chunks) was roughly even to +6% at 128K; REJECTED. Only the native baseline 256-chunk layout is kept.

### 1.8 Gluon scorer layout/prefetch/packed/occupancy micro-probes (Dec 15, runs 49554081458, 49555447234, 49556250376, 49556933532, 49557695119)

| Branch (commit) | Hypothesis | Result at 8K b16 / 128K b8 (vs baseline) | Verdict |
|---|---|---|---|
| minimax-mi355x-gluon-index-prefetch (run 49554081458) | Register prefetch of compact NVFP4 index tiles | 8K b16: -23% to -68%; 128K b8: -77% | REJECTED (regression) |
| minimax-mi355x-gluon-index-prefetch (run 49555447234, c2068f5d "preserve vector loads") | Prefetch with vector loads retained | 8K b16: +12.1% (c64) to -18.9% (c256); 128K b8: -26% to -29% | REJECTED (mixed, net negative at 128K) |
| minimax-mi355x-gluon-index-packed (run 49556250376, 083b420b) | Packed E2M1 -> bf16 conversion | 8K b16: +4.8% (c64) to -22.7%; 128K b8: -26% to -28% | REJECTED |
| minimax-mi355x-gluon-index-layout (run 49556933532, b2a8d309) | MFMA lane order / direct loads | "direct" c128 at 8K b16 +18.5%, at 128K b8 -8.6%; direct c256 +4.1% at 128K b8 | INCONCLUSIVE (single-chunk-size winners do not hold across contexts) |
| minimax-mi355x-gluon-index-occupancy (run 49557695119, 300817a4) | Wave count (occupancy) at 128K | direct c256: +3.0% at 128K b8; baseline8 -27.6% | REJECTED (only +2 to +4% at 128K, reverses at 262K b16 for "direct" +2.3%; not robust) |

### 1.9 NVFP4 index: fp4-index-* probes (Dec 11 to 14)

| Date | Run | Branch | Hypothesis | Result | Verdict |
|---|---|---|---|---|---|
| Dec 11 | 48766626411 | minimax-mi355x-nvfp4-cache | Packed NVFP4 index cache (288e534f) | FP4 index DSpark real: paths pass; synthetic 2.88 8K-1K C16: 1681.7 tok/s (TPOT 9.06 ms, TTFT 369.6 ms, run 48783140626 is BF16 index; 48786812579 FP4 index = 1532.4 tok/s, TPOT 9.95) | MIXED. BF16 index at 1681.7 vs FP4 index 1532.4 at C16 in that pair |
| Dec 11 | 48790658267 | nvfp4-cache | Accuracy | Pass (no GSM8K % parsed from log) | KEPT (accuracy gate) |
| Dec 11 | 48793977271 (probe), 48799866368 (unpack), 48800852385 / 48802017216 (load) | fp4-index-probe, fp4-unpack, fp4-load | Isolated NVFP4 vs BF16 index cost at 8K/128K | FP4 probe 49208424346 (BF16 vs NVFP4, isolated): decode 8K b1 +5.1%, 8K b16 +12.1%, 128K b1 +41.8%, 128K b16 +33.3%; prefill 8K b1 q2048 +48.2%, 128K b1 q2048 +125.3%, 128K b16 q128 +80.7% (all slower) | REJECTED as a default index for prefill; decode is slower too at every context measured |
| Dec 11 | 48809737727, 48810908616, 48815168070 | fp4-partition | Partition prefill index scoring across visible key blocks (1e955a3e) | Passed 8K/128K partitions, synthetic 8K-1K C16 pass; accuracy pass | KEPT (correctness) with the partition-bounds fix (7be0afb7) |
| Dec 11 | 48806113884, 48819193312, 49299164226, 49304196383 | fp4-profile, fp4-profile-separated, native-fp4-prefill (128K C16 Top10), native-profile-windows | Separate prefill vs decode windows for profile | Failed: `minimax_amd_smoke` subprocess error (profile tooling) | INCONCLUSIVE: profile capture failed; re-run in 1.10 |
| Dec 14 | 49208424346 | minimax-mi355x-fp4-expert-timing | Native MXFP4 experts vs MXFP8 (Quark) | Expert timings at TP4 (isolated): tokens 1: native 0.020 ms vs MXFP8 0.036 (-45.7%); tokens 16: 0.069 vs 0.139 (-49.9%); tokens 64: 0.139 vs 0.287 (-51.7%); tokens 2048: 0.288 vs 0.530 (-45.6%). TP8 similar | KEPT (native FP4 experts are about 2x faster on MoE than MXFP8; activation precision differs; reference rel-L2 0.002) |
| Dec 14 | 49216032326 | minimax-mi355x-fp4-index-decode-tune | Launch geometry (chunks, warps, stages) for NVFP4 decode scorer | 128K b1 q1: base 0.0673 ms -> best 0.0199 ms (256/4/1), -70.4%; 128K b1 q4: 0.0532 -> 0.0163 (256/4/2), -69.4%; 8K b1 q4: -15.6%; 128K b16: +1.8% to +3.6% only; 8K b16 0% | KEPT as a candidate: large win at batch 1 long context (-70%); small at batch 16 (+2 to +4%). Bitwise-identical scores |
| Dec 14 | 49218764557 (failed, collection), 49220017203 (passed) | fp4-index-vector (cdc0dd21, bedeeb90) | Direct vector reduction vs matrix FP4 index scoring | 128K b1 q1: base 0.0672 -> vector 256/8 0.0166 (-75.3%); 128K b1 q4: 0.0528 -> 0.0357 (-32.4%); 128K b16 q1: 0.1955 -> 0.1435 (-26.6%); 8K b1 q1: -15.3%; 8K b16 q1: -15.8%; matrix at q4 unchanged | KEPT as a candidate for q=1 decode at long context; matrix kept for q=4 (scores within rtol 2e-5, same top-K) |
| Dec 14 | 49220927347 | minimax-mi355x-native-fp4-cache | AgentX C16 with native FP4 index + native cache | AgentX 1.0.14 replay, 3600 s: 447.1 tok/s out; 1662 requests; 0 errors | REJECTED vs gluon index (see 1.10): lower throughput than 49519725362 |

Failures in this group (root causes):
- 48762704090, 48763316833: `test_speculative_sampling_args.py` (triton sampled DSpark synthetic rules): test regression, fixed in 2811c0f5 / 4ca5c6aa.
- 48764563797 (`test_msa_nvfp4_index.py` prefill-and-decode-graph): test regression before fix 7be0afb7.
- 48769077254: server startup `Scheduler process 1 exited` for the BF16 index DSpark_sa C16 (runtime crash during startup, not reproduced later).
- 48795299195: `tail: tests.log` missing (artifact path bug in workflow).
- 49205196940, 49206993388, 49218764557: missing test module (`amd/gfx950/ops/moe/test_gluon_mxfp4_a4w4_gfx950.py`), `ModuleNotFoundError test.runtime` and `test.ci_system`: test-tree path bugs, fixed in 397647c9 / bedeeb90.
- 49234484612: Triton `fp_downcast_rounding` assertion (compiler-level, in gluon check).
- 49281622707, 49282509549: gluon tiles PR-check failures (`test_gluon_minimax_mxfp8.py`, low-small_decode/prefill, large_sorter): fixed by the bk512 branch (49287189476 success).
- 48717216308: exit code 137 (OOM / killed) during agentic debug; not repeated.

### 1.10 Native FP4 experts / Quark MXFP4 (Dec 14, branches minimax-mi355x-quark-mxfp4, quark-fp4-serving, native-fp4-prefill, sa-c16)

| Run | Config | Result | Verdict |
|---|---|---|---|
| 49206993388 (fail), 49207839789 (pass) | quark-mxfp4 loader + kernel checks | Kernel suite 153 + 35 + 10 passed (49207839789) | KEPT as correctness |
| 49209089416 | quark-fp4-serving smoke | pass | KEPT |
| 49210981429 | synthetic 2.88, 8K-1K C16 | pass (no tok/s in the log) | INCONCLUSIVE |
| 49213663808 | real accuracy | pass | KEPT (accuracy gate) |
| 49216755646 | long context | pass | KEPT |
| 49291916192 | Long context PF4096 | pass | KEPT (correctness) |
| 49294898202 | 8K-1K C16 synthetic 2.88 | pass (throughput not parsed) | INCONCLUSIVE |
| 49489428723 (run) | SA C16 (`sa_c16`) AgentX 1.0.14, 3600 s, synthetic 4.04, nvfp4 index, moe=gluon, maxseqs 32 | 517.7 tok/s out; 2023 req; 0 errors | Baseline for the SA C16 row |
| 49519725362 | agentic TP4 C16 with Gluon index (4fd3c342) | 613.3 tok/s out; 2263 req; 0 errors | KEPT: best AgentX C16 number (+18.5% over 49489428723, +37.2% over 49220927347) |

Native FP4 expert microbenchmark (50051105648, branch minimax-native-fp4-index, 1ff4467b / 96ac514a; synthetic kernel, NOT end-to-end): NVFP4-cache query format speedup 0.95 to 1.0 (no gain); E2M1 query format 1.24x to 1.35x vs baseline but top-16 overlap drops to 0.81 to 0.88 (accuracy risk). Verdict: REJECTED for the query path (top-k overlap loss); native E2M1 query is an open lead (see section 3).

Failures: 49473707143, 49487225456 (cancelled quark AgentX, runner shutdown); 49508482025 (sa_c16 profile server settings); 49299164226 (gluon profile, `--moe-backend gluon`, server subprocess).

### 1.11 SA C16 / HIP queues / alignment (Dec 11 to 15, branches minimax-mi355x-sa-c16, sa-profile, sa-hip-queues, sa-alignment)

| Date | Run | Branch | Hypothesis | Result | Verdict |
|---|---|---|---|---|---|
| Dec 11 | 48762704090, 48763316833 | sa-alignment | DSpark sampled synthetic alignment | Test failures (triton sampling rules) | REJECTED then fixed (2811c0f5) |
| Dec 15 | 49489428723 | sa-c16 | SA scheduling at C16 (AgentX, 3600 s) | 517.7 tok/s | Reference (see 1.10) |
| Dec 15 | 49512132100 | sa-hip-queues | HIP queue controls (DEBUG_HIP_DYNAMIC_QUEUES, HSA_TOOLS_DISABLE_REGISTER env) | Profile suite 146 files, pass; kernel-results all success | INCONCLUSIVE: throughput not measured in this run (profile only). Profile shows `iris_lamport_residual_rmsnorm` at 58.5% of summed kernel time (17095.5 ms total) in the prefill-wave diagnostic |
| Dec 15 | 49508482025 | sa-profile | SA C16 separate prefill and decode waves | Fail: `minimax_amd_smoke --server-settings sa_c16` subprocess | REJECTED for now (test bug, fixed in ed568d7c / 50e71ff8) |

Key finding (SA HIP queues profile, 49512132100 artifacts): in the long-context profile, `iris_lamport_residual_rmsnorm` is the dominant kernel (58.5% of summed time), followed by NCCL allgather (14.9%), `_prefill_block_score_kernel` (8.9%) and `_sparse_prefill_kernel` (6.8%). This is a summed-across-ranks diagnostic, not wall time.

### 1.12 Decode-wait probe (Dec 15, run 49545807663, branch minimax-mi355x-decode-wait-probe, a07b7c4f)

Hypothesis: profiler (Proton / CPU Proton) changes decode throughput; measure it in isolation before using profiler numbers.

Results (fixed-wave, TP4, 132096/1024, median of 2 rounds):

| Mode | C4 | C8 | C16 |
|---|---|---|---|
| idle (no profiler) | 952.6 | 1503.2 | 2069.8 |
| proton | 905.1 (-5.0%) | 1449.2 (-3.6%) | 2010.1 (-2.9%) |
| cpu_proton | 897.6 (-5.8%) | 1430.4 (-4.8%) | 1997.4 (-3.5%) |

Kernel breakdown at C16 (cpu_proton, summed over ranks, 934.97 ms total): iris_lamport_residual_rmsnorm 45.2% (1920 calls, mean 220 us), gluon_mm_mxfp8_decode_gfx950 13.3% (4240 calls, mean 29.4 us), gluon_msa_nvfp4_decode_scores_gfx950 8.1% (960 calls, mean 79.0 us), gluon_mxfp4_a4w4_moe_apply_stage1 7.2%, moe_apply_decode_stage2 3.3%, _sparse_decode_kernel 3.3%, iris_pull_allgather 2.3%, _dsa_logits_topk 2.3%, quantize_fp8_group32_ue8m0 2.1%.

Verdict: KEPT as a methodology finding. Profiler overhead is 3% to 6% at decode; profile numbers must be labeled and not used as serving throughput. The decode bottleneck is the Iris residual RMSNorm all-reduce path (45% of decode kernel time at C16), not the GEMMs (13%). This redirects effort away from GEMM tile work.

### 1.13 Proton profiling (Dec 7, minimax-mi355x-proton, minimax-amd-profile-metadata)

Runs 47800475850, 47807295324, 47814721063 (C8, 8K-1K, DSpark, proton, PF1024/512/2048): 1106.6 / 1102.4 / 1138.7 tok/s; TPOT 6.91 / 6.92 / 6.74 ms. Non-profiled DSpark C8 baseline in the same week (47784246132): 1050.7 tok/s. Verdict: INCONCLUSIVE because the proton runs themselves are slightly faster than an unprofiled run; treat as noise, do not claim a gain. Prefill chunk sizes PF512/PF1024/PF2048 had no clear effect.

Failures: 47773626415, 47781241008 (profile), 47779984094 (artifact upload 403); 47793286846, 47793933490: `Invalid pattern '.../../.minimax-results'` (workflow path bug, fixed in 428d360f).

### 1.14 Iris probe (Dec 7, minimax-amd-iris-probe, f2e05939 / a5ab48b2)

Hypothesis: Iris (distributed reduction) path with matching BF16 arithmetic changes the residual/rmsnorm numerics or cost. Runs 47887411618 (conclusion success, but the log shows a GitHub DNS `fatal: unable to access` during checkout, so the test set may not have run) and 47889105351 (success). Verdict: INCONCLUSIVE for speed and for correctness on 47887411618. This probe later proved to be the top decode cost (1.13: 45% of kernel time), so the next step is a Iris/residual-fusion study, not done.

### 1.15 AgentX (agentic) replay work (Dec 7 to 11)

- Dec 7: 47819908831 (AgentX C64, 60 min, PF1024) failed: the AgentX step exited 1 (root cause not parsed from log); 47825648503 failed the same way.
- Dec 10: 48579107848, 48591787169 failed with `ValueError` in the agentx client; fixed by 55fee463 (initialize AgentX worker caches before replay).
- Dec 11: 48717216308 killed (exit 137); 48730844068 (agentic-debug, C16, PF2048, KV 8388608) **success**: 405.8 tok/s out, 1437 requests, 0 errors.
- Dec 14: 49220927347 (native-fp4-cache, C16): 447.1 tok/s, 1662 req, 0 errors.
- Dec 15: 49489428723 (sa-c16, C16, synthetic 4.04, nvfp4 index, moe gluon, maxseqs 32): 517.7 tok/s, 2023 req.
- Dec 15: 49519725362 (gluon-index-serving, C16): **613.3 tok/s**, 2263 req.

Verdict: KEPT in the progression. Gluon NVFP4 index + DSpark synthetic 4.04 + gluon MoE at C16 is the best AgentX C16 so far.

### 1.16 Index-perf (Dec 17, minimax-mi355x-index-perf, PR #4803 validation; runs 50026007381, 50030517517, 50033376199, 50066336421)

Measured on TP4, target-only (no DSpark), `minimax-index-perf.sh` with "scorer", "main-repeat", "prefill" arms. Workloads: 8K input with 70% shared prefix; 128K fully-warm decode (99.9% prefix hit). Median of repeats (n=10 for 50026007381 and 50030517517; n=5 for the prefill arm runs):

| Run (arm) | 8K 70%-prefix C4 | C8 | C16 | 128K warm-decode C4 | C8 | C16 |
|---|---|---|---|---|---|---|
| 50026007381 (start / scorer-first) | 502.8 | 818.7 | 1178.2 | 534.6 | 825.8 | 1155.0 |
| 50030517517 main-repeat | 533.0 | 863.9 | 1221.3 | 616.8 | 962.4 | 1377.4 |
| 50030517517 scorer | 578.3 | 925.7 | 1288.6 | 525.2 | 956.3 | 1379.6 |
| 50033376199 prefill (PR) | 583.3 | 920.1 | 1289.2 | 635.8 | 1045.7 | 1491.3 |
| 50066336421 prefill (PR, rerun) | 574.6 | 928.8 | 1290.7 | 613.1 | 1022.5 | 1511.0 |

Units: output tok/s. TPOT and TTFT per arm are in /c/work/art/bench_rows.jsonl.

Verdict:
- Scorer arm vs main-repeat at 8K-70%: +8.5% at C4 (578.3 vs 533.0), +5.5% at C16 (1288.6 vs 1221.3). At 128K warm decode the scorer is flat to main-repeat (C16 1379.6 vs 1377.4). Scorer-arm gains are small and not clearly separable from run-to-run noise.
- Prefill-split arm (50033376199 / 50066336421) is the best measured: 128K warm decode C16 +8.3% vs main-repeat (1491.3 vs 1377.4, n=5 each). 8K-70% C16 is flat vs the scorer arm (1289.2 vs 1288.6). KEPT as the PR candidate (#4803 partition work).
- The first run 50026007381 was cancelled mid-way and has a different arm composition (its 128K C16 median of 1155.0 is about 29% below the prefill arm). Do not use that cross-run delta as a win; the valid comparison is prefill vs main-repeat within the same run family.

Also in this window: 50064428110 (PR accuracy/throughput) failed on a `Not a valid object name` ref (rebased), and 50068425420 failed (`pytest` usage error), 50069063374 (PR runtime regressions) passed.

### 1.17 Index accuracy and serving validation (Dec 17)

| Run | What | Result |
|---|---|---|
| 50005455519, 50005740333 | NVFP4 index correctness (mi350x-index-validation) | Failures: `HEAD^` / `ambiguous argument` in CI checkout (workflow bug) |
| 50006067721 | NVFP4 index correctness | **success** |
| 50014355121, 50020586808 | serving TP4/TP8 NVFP4 index | Failure: `Host GPU admission did not become idle before the deadline` (runner busy) |
| 50034201297 | full GSM8K, main arm | 96.9% (1319 q); workflow then fails in reporting (`'list' object has no attribute 'strip'`) |
| 50038122660 | full GSM8K, run title says "prefill"; the log table column reads "main" (label ambiguous) | **96.7%** (1275/1319 correct; threshold 0.95); passed |
| 50064428110 | prefill accuracy | 97.1% (1281/1319) for one arm, 96.9% (1278) other arm; passed |
| 50066336421, 50033376199 | prefill split validation | success |
| 50076195520 | GPU ownership (mi350x) | success |

Verdict: KEPT. Accuracy holds (96.7% to 97.1% vs threshold 95%) for the NVFP4 index with prefill partition.

### 1.18 Native FP4 index scoring in the PR (Dec 17, minimax-mi355x-native-fp4-index, PR #4806)

Commits 1ff4467b ("compare native FP4 and FP8 MiniMax index scoring"), 8adb8f54 ("repeat native index scores with shared prefix pages"), 96ac514a ("integrate experimental MXFP4 MiniMax index scoring").

| Run | Result | Verdict |
|---|---|---|
| 50051105648 (native FP4 scorer trial) | Synthetic kernel: NVFP4-query speedup 0.95 to 1.0 (no gain); E2M1-query 1.24x to 1.35x but top-16 overlap 0.81 to 0.88 | REJECTED for default; INCONCLUSIVE for E2M1 path (accuracy risk) |
| 50052461533 (repeat, shared prefix) | pass | INCONCLUSIVE |
| 50067159908 (integration checks) | pass | KEPT as correctness only |

---

## 2. Summary numbers

### 2.1 Decode path (target-only, no DSpark, 8K-1K, tok/s; TPOT ms)

| Concurrency | Baseline (untuned) | Tuned (decode-benchmark / combined) | Change |
|---|---|---|---|
| C8 (DSpark, 8K-1K) | 1063.3 to 1095.6 (TPOT 6.96 to 7.10) | 1218.8 to 1230.1 (TPOT 6.18 to 6.31) | +11.3% to +15.7% |
| C32 (target-only, 8K-1K) | 1494.2 to 1495.2 (TPOT 18.8) | 1629.8 to 1642.1 (TPOT 16.9 to 17.03) | +9.0% to +9.9% |
| C64 (combined, 8K-1K) | n/a | 2406.2 (TPOT 24.8, TTFT 833 ms) | reference |

### 2.2 DSpark best serving numbers (8K-1K)

| Concurrency | Config | tok/s | TPOT ms |
|---|---|---|---|
| C1 | DSpark, mi355x-benchmark 47791941430 | 254.2 | 3.69 |
| C8 | DSpark, mi355x-benchmark 47784246132 (earlier, unprofiled) | 1050.7 | 7.21 |
| C8 | DSpark, tuned 48108562295 | 1230.1 | 6.18 |
| C16 | DSpark, mi355x-benchmark 47791941430 | 1464.2 | 10.35 |
| C32 | DSpark, gemm64-dspark 48549137592 | 2141.4 | 14.16 |
| C32 | DSpark, mi355x-benchmark 47791941430 | 1961.4 | 15.63 |

### 2.3 Long context (TP4, 128K, fixed wave, unprofiled, tok/s)

| Concurrency | Baseline (before) | Best measured candidate | Change |
|---|---|---|---|
| C4 | 927.3 to 938.1 | 938.5 (M128) / 949.0 (metadata) | +0% to +2% (noise band) |
| C8 | 1476.7 to 1484.8 | 1508.9 (M128) / 1526.1 (metadata) | +1% to +3% |
| C16 | 2053.6 to 2086.0 | 2161.3 (M128 rerun) | +3.5% to +5.2% |
| C16, warm decode (index-perf, not fixed-wave) | 1377.4 (main-repeat) | 1491.3 to 1511.0 (prefill split) | +8.3% to +9.7% |

### 2.4 AgentX replay (3600 s, DSpark synthetic)

| Config | Concurrency | tok/s out | Requests |
|---|---|---|---|
| agentic-debug 48730844068 | C16 | 405.8 | 1437 |
| native-fp4-cache 49220927347 | C16 | 447.1 | 1662 |
| sa-c16 49489428723 | C16 | 517.7 | 2023 |
| gluon-index-serving 49519725362 | C16 | 613.3 | 2263 |

### 2.5 Current best serving config (from artifact server-command.json, run 49519725362 and 49489428723)

```
ts serve /share_nfs/models/amd/MiniMax-M3.1-Flash-Quark-MXFP4
  --served-model-name minimax-m3.1-flash
  --tensor-parallel-size 4 --dtype bfloat16
  --kv-cache-dtype fp8_e4m3
  --msa-index-cache-dtype nvfp4
  --attention-backend triton
  --moe-backend gluon
  --draft-moe-backend aiter_mxfp8
  --max-model-len 1048576 --gpu-memory-utilization 0.85
  --max-num-seqs 32 --chunked-prefill-size 32768 --max-prefill-tokens 32768
  --prefill-graph-max-tokens 2048 --prefill-graph-capture-token-sizes 2048
  --max-cudagraph-capture-size 32 --cudagraph-capture-sizes 1 2 4 8 16 32
  --speculative-algorithm DSPARK --speculative-draft-model-path .../dspark
  --speculative-num-steps 7 --speculative-num-draft-tokens 8 --speculative-eagle-topk 1
  --sampling-backend triton --enable-speculative-sampling
  --speculative-rejection-sample-method synthetic --synthetic-acceptance-length 4.04
  --allow-reload-forward --enable-nan-detection --trust-remote-code
  --enable-prefix-caching --disable-kvstore --enable-metrics --metrics-port 8081
```

Note: the 49220927347 run used `--max-num-seqs 128` and `--chunked-prefill-size 2048`, so it is not the same config as 49519725362.

---

## 3. (a) Measured wins with magnitudes

| # | Win | Run(s) | Magnitude | Confidence |
|---|---|---|---|---|
| 1 | Tuned decode GEMM / combined decode at C8 (DSpark) | 48095740496 / 48114744238 vs 48101886209 / 48108562295 | +11.3% to +15.7% tok/s | High (matched A/B, 2+ repeats each) |
| 2 | Tuned decode at C32 (target-only) | 48491290124 / 48508607924 vs 48495240379 / 48504167078 / 48519488638 / 48538122339 | +9.0% to +9.9% | High |
| 3 | Gluon NVFP4 index decode scorer (isolated) | 49515520209 | 8K: +22.7% (b1), +37.5% (b16); 128K: +51% to +78% | High for kernel; serving effect only indirect |
| 4 | NVFP4 decode scorer launch-geometry tune (256 chunks, 4 warps) | 49216032326 | 128K b1: -70%; 8K q4 b1: -15.6% | High for kernel, bitwise identical |
| 5 | Native FP4 experts vs MXFP8 (MoE, isolated) | 49208424346 | -45% to -52% latency per token count (TP4 shapes) | High for kernel; activation precision differs |
| 6 | Index-perf prefill split (PR #4803 candidate) | 50033376199 / 50066336421 vs 50030517517 main-repeat | 128K warm decode C16 +8.3% to +9.7%; 8K-70% C16 +5.5% | Medium (n=5, different arms) |
| 7 | M128 projection tile qualification | 49561260441 (kernel); 49571615213 / 49583918073 (serving) | Kernel: -11% to -20% on qkv/attn-out/gate-up; serving: C16 +2.2% to +5.2% | Medium (serving inside drift band) |
| 8 | AgentX C16 best (gluon index serving) | 49519725362 | 613.3 tok/s (vs 447.1 native-fp4-cache, +37%; vs 517.7 sa-c16, +18.5%) | Medium (single 3600 s replay) |
| 9 | DSpark C32 best serving | 48549137592 | 2141.4 tok/s, TPOT 14.16 ms | Medium (single run) |

---

## 4. (b) Dead ends (do not repeat without a new idea)

1. **Gluon prefill NVFP4 index scorer** (49534250062): -21% to -63% slower than portable at every context and query length. Keep portable prefill.
2. **FP4 NVFP4 index scorer as default vs BF16 index** (49208424346): decode +5% to +33%, prefill +48% to +125% slower. Index format reduction does not help until the kernel is restructured.
3. **Gluon register prefetch of NVFP4 index tiles** (49554081458, 49555447234): 8K b16 -23% to -68%, 128K b8 -26% to -77%.
4. **Packed E2M1 -> bf16 conversion in the index scorer** (49556250376): 128K b8 -26% to -28%.
5. **Direct (8-wide query) index scorer variants** (49557695119): -7% to -62%.
6. **Group-32 quant tile of 16 groups/CTA, 1 warp** (49551642043): -4.2% average, up to -40.8% at rows=1.
7. **Native E2M1 query path for NVFP4 index** (50051105648): top-16 overlap drops to 0.81 to 0.88 (accuracy risk), speedup 1.24x to 1.35x only in synthetic kernel.
8. **NVFP4-cache query format (e4m3_nvfp4_cache)**: speedup 0.95 to 1.0 (no gain).
9. **Proton profiler for throughput claims**: profiler adds 3% to 6% overhead; any profiled number is not a serving result.
10. **Metadata / prep register cache** (49576590959): +0.4% to +2.0%, inside noise. Not worth keeping alone.
11. **AgentX native-fp4-cache C16** (49220927347): 447.1 tok/s, lower than gluon-index-serving 613.3 and sa-c16 517.7 (different config, but the net picture is no win).
12. **Decode with FP8 index on TP8** (48052003083, 48085365134, 48096803543): failures (artifact upload / network / DNS), no valid numbers.

---

## 5. (c) Promising leftovers (not finished)

1. **Iris residual RMSNorm (`iris_lamport_residual_rmsnorm`)**: 45% of decode kernel time at C16 (49545807663, 220 us mean, 1920 calls per profile window) and 58.5% of the prefill-wave diagnostic (49512132100). Largest single target; no experiment has changed it yet. Iris probe (minimax-amd-iris-probe) tested only correctness/paths.
2. **FP4 index decode-tune + vector combined**: each is a measured win (-70% at 128K b1 q1/q4; -75% at 128K b1 q1 vector). The two have not been combined or serving-tested. Expected to stack only at batch 1 (batch 16 gains are +2% to +26%).
3. **Gluon NVFP4 scorer + prefill split + FP4 experts** as one serving config: each is validated separately; no run puts all three together at C16/C32 with GSM8K on the same arm. The index-perf work (PR #4803) has prefill split but still on the portable/main arms.
4. **M128 tile serving confirmation**: C16 gain is +2.2% to +5.2% over two reruns. Needs an interleaved A/B/A with 10+ rounds or a longer AgentX run to confirm.
5. **Native E2M1 query with accuracy guard**: 1.24x to 1.35x synthetic speedup, but top-16 overlap 0.81 to 0.88. Needs a top-k recall gate on real prompts before any serving run.
6. **SA HIP queue controls** (49512132100): profile captured, no throughput measurement; the env knobs (DEBUG_HIP_DYNAMIC_QUEUES, HSA_TOOLS_DISABLE_REGISTER) were tested only for presence in the library list.
7. **TP8 FP8 index decode** (48052003083 and retries): never ran to completion (infra failures).
8. **AgentX C32/C64 with the current gluon-index config**: only C16 has a passing 3600 s run on the current config; C64 AgentX failed (47819908831, 47825648503).
9. **Native FP4 expert path at serving level with GSM8K on the same arm** (49213663808 passed accuracy, but throughput for synthetic 2.88 at 8K-1K C16 not parsed from logs, 49210981429 and 49294898202).

---

## 6. (d) Key throughput numbers, baseline vs optimized

| Context / concurrency | Baseline | Best optimized | Run | Change |
|---|---|---|---|---|
| 8K-1K DSpark C8 | 1063.3 to 1095.6 tok/s | 1218.8 to 1230.1 tok/s | 48108562295 | +11.3% to +15.7% |
| 8K-1K DSpark C16 | 1464.2 tok/s (47791941430, pre-tune) | n/a in tuned form | n/a | n/a |
| 8K-1K DSpark C32 | 1961.4 tok/s (47791941430) | 2141.4 tok/s (gemm64-dspark) | 48549137592 | +9.2% |
| 8K-1K target-only C32 | 1494.2 to 1495.2 tok/s | 1629.8 to 1642.1 tok/s | 48495240379 / 48504167078 | +9.0% to +9.9% |
| 8K-1K target-only C64 | n/a | 2406.2 tok/s | 48047695970 | reference |
| 128K fixed-wave C4 | 927.3 to 938.1 tok/s | 938.5 to 949.0 tok/s | 49571615213 / 49576590959 | +0% to +2% (noise) |
| 128K fixed-wave C8 | 1476.7 to 1484.8 tok/s | 1508.9 to 1526.1 tok/s | 49571615213 / 49576590959 | +1% to +3% |
| 128K fixed-wave C16 | 2053.6 to 2086.0 tok/s | 2161.3 tok/s | 49583918073 | +3.5% to +5.2% |
| 128K warm decode C16 (index-perf) | 1377.4 tok/s (main-repeat, same run family) | 1491.3 to 1511.0 tok/s (prefill split) | 50033376199 / 50066336421 | +8.3% to +9.7% (within-family only) |
| 8K 70%-prefix C16 (index-perf) | 1221.3 tok/s (main-repeat) | 1289.2 to 1290.7 tok/s | 50033376199 / 50066336421 | +5.5% to +5.7% |
| AgentX C16 (3600 s) | 447.1 tok/s (native-fp4-cache) | 613.3 tok/s (gluon-index-serving) | 49220927347 -> 49519725362 | +37.2% |

Note: "8K-1K" and "128K" in this table are (a) the DSpark/target 8K-1K serving benchmark and (b) the fixed-wave 128K prompt, 1024 out, and warm-decode workloads. The 128K warm-decode C16 numbers are from a different harness than the 128K fixed-wave C16 numbers and should not be compared directly.

### Current best known serving config and flags

The best AgentX C16 config is artifact server-command.json of run 49519725362 (above, section 2.5). Key differences from earlier configs: `--msa-index-cache-dtype nvfp4`, `--moe-backend gluon`, `--synthetic-acceptance-length 4.04`, `--max-num-seqs 32`, `--chunked-prefill-size 32768`, `--speculative-num-steps 7`, `--speculative-num-draft-tokens 8`. Model path: `/share_nfs/models/amd/MiniMax-M3.1-Flash-Quark-MXFP4`. The best measured DSpark throughput for 8K-1K is from the decode-tuned branch (48108562295, C8 1230.1 tok/s) and the gemm64-dspark branch (48549137592, C32 2141.4 tok/s), which used `--moe-backend aiter_mxfp8` (not gluon). The two best numbers therefore come from different MoE backends. The combined best configuration (gluon MoE + tuned decode GEMM + NVFP4 index with decode-tune) has not been measured as one serving run.

---

## Appendix: open PRs (lightseekorg/tokenspeed, all OPEN as of 2026-12-17)

- #4803 minimax-amd-nvfp4-index-score: packed NVFP4 index cache + Gluon scoring
- #4806 minimax-amd-native-fp4-index: native MXFP4 index scoring
- #4304 minimax-amd-validation: CI gates

## Appendix: data not recovered

- Serving tok/s for several Quark FP4 DSpark synthetic 2.88 C16 runs (49210981429, 49294898202) and FP4-index C16 pair beyond the ones in section 1.9: the log lines did not expose the throughput record in the parsed format.
- GSM8K accuracy for runs 48790658267, 48815168070, 49213663808 (log summary not parsed).
- Some ids in section 1.1 (47811325982 etc.) only have CI pass/fail, no measured numbers.
