> **Working notes, partly superseded by [README](README.md) section 2.** P5 and P6 say the all-gather and RCCL call sites were not traced; they were afterwards: the all-gathers are the chunked LM-head logits gather (fixed upstream by the 16 MiB window), and the RCCL calls are DSpark draft-layer all-reduces (fixed on this branch). Model dimensions here are partly assumed, as stated.

# MI355X fabric all-reduce analysis (read-only)

Repo: /c/work/ts2, branch comm-allreduce-mi355x-glm53-minimax, HEAD 61462b2b. No GPU was used. Model outputs are labelled MODEL; only numbers from the brief or the repo are labelled MEASURED. Nothing was committed or pushed.

Path prefixes: K = /c/work/ts2/tokenspeed-kernel/python/tokenspeed_kernel/ops/communication, R = /c/work/ts2/python/tokenspeed/runtime.

## Part 1. Platform facts (web)

Labels: SPEC = vendor, MEASURED = benchmark, PRESS = third party.

| Item | Value | Label | Source |
|---|---|---|---|
| xGMI links per GPU, 8-GPU OAM | 7, direct full mesh, no switch | SPEC | https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/product-briefs/amd-instinct-miI355x-platform-brochure.pdf |
| Per-link peak | 144 GB/s bidirectional (72 per direction) | SPEC | https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html |
| Per-link, third party | 153.6 GB/s bidirectional (76.8 per direction) | PRESS | https://gpusmith.com/hardware/gpus/amd-instinct-mi355x ; https://www.aquanode.io/blog/amd-mi355x-guide |
| Per-link, low | 72 GB/s | PRESS, unconfirmed | https://topnotchnote.com/gpu/nvlink_infinity_fabric |
| 8-way collective aggregate | 537.6 GB/s (implies 76.8 per direction per link) | MEASURED (Zyphra) | https://www.zyphra.com/our-work/benchmarking-zyphra-inference-production-performance-on-mi355x |
| Aggregate, 7 x 153.6 | ~1075 GB/s bidirectional | PRESS; AMD publishes no per-GPU aggregate | https://www.tomshardware.com/pc-components/gpus/amd-announces-mi350x-and-mi355x-ai-gpus-claims-up-to-4x-generational-gain-up-to-35x-faster-inference-performance |
| Scale-out links per GPU | 1 (128 GB/s) | SPEC | https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html |
| XCDs | 8 | SPEC (ROCm docs) | https://rocm.docs.amd.com/en/latest/how-to/rocm-for-ai/inference-optimization/workload.html |
| MI300X per-link | 128 GB/s bidir, 7 links, 896 total | SPEC | https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/data-sheets/amd-instinct-mi300x-platform-data-sheet.pdf |
| MI300X per-link raw / usable | 64 raw, ~48 usable; 310-330 GB/s practical per GPU | MEASURED (TransferBench) | https://rocm.blogs.amd.com/software-tools-optimization/mi300x-rccl-xgmi/README.html |
| MI300X collective bw, 2/4/8 GPUs | 64 / 192 / 448 GB/s, ~70% of peak | PRESS, config unverified | https://arxiv.org/pdf/2510.27583 |
| MI300X p2p latency, 64 KiB | ~5 us (H100 ~2.5 us) | PRESS, unverified | https://arxiv.org/pdf/2510.27583 |
| MI350X RCCL 8 GPU, 8 B | 58.6 us out-of-place, 49.7 us in-place | MEASURED | https://instinct.docs.amd.com/projects/system-acceptance/en/latest/common/rccl-benchmarking.html |
| MI350X RCCL 8 GPU, 8 GB in-place busbw | 367.5 GB/s | MEASURED | same |
| MI300X small-message AR, Tree+LL vs Ring+Simple | 2-3x lower latency under 256 KB | MEASURED, relative only; CPX/NPS4/64 ranks, not 8-GPU SPX | https://rocm.blogs.amd.com/software-tools-optimization/cpx-rccl-tuner/README.html |
| Infinity Cache latency | ~218 ns, 11.9 TB/s measured | MEASURED, single GPU | https://chipsandcheese.com/p/testing-amds-giant-mi300x |
| L2 per XCD | MI300X 4 MB per XCD, not coherent across XCDs | PRESS | https://chipsandcheese.com/p/amds-cdna-3-compute-architecture |

Not found: peer read vs write latency in us on MI300X/MI355X; whether a remote store is posted; measured system-scope atomic or fence cost; MI355X L2 per XCD and MALL size; RCCL 8 KB to 256 KB latency on 8-GPU MI300X/MI355X. The arXiv 2410.00801 paper is MI250X, not MI300/MI355, so its numbers (for example 68.2 us RCCL at 1 MiB) are not used. The ROCm MI350 page and the LLVM AMDGPUUsage table were not fetchable.

Cache-bit mapping (sc0/sc1/nt) is PRESS only, from search snippets (https://clang.llvm.org/docs/AMDGPUBuiltinReference.html ; https://lists.llvm.org/pipermail/llvm-commits/Week-of-Mon-20231030/1234781.html). The snippets disagree on the gfx942 system-scope bits. Do not rely on them without the current AMDGPUUsage table (https://llvm.org/docs/AMDGPUUsage.html).

Conflicts: per-link 144 (AMD) vs 153.6 (third party); MI355X allreduce bar 304 vs 350 GB/s (https://github.com/ROCm/cvs/pull/577 vs https://github.com/ROCm/cvs/pull/575); MI300X 64 raw vs 48 usable vs 128 bidir.

Link rate used by the model: B = 62.6 GB/s per link per direction. This is fitted to the measured row-owned kernel (Part 3), not measured as a link. It lies between the 48 GB/s usable MI300X figure and the 76.8 third-party figure. It is the least certain parameter.

## Part 2. Code map (AMD decode all-reduce)

### 2.1 Dispatch

Fused AR + residual + RMSNorm, `allreduce_residual_rmsnorm` (K/allreduce_fusion.py:396-502). On AMD it returns None for block-quant FP8, reduce-scattered residual, partial norm output, non-2D input, or no residual (:436-444). The Iris route needs CUDA, contiguous BF16, matching shapes, weight (hidden,), world > 1, and tokens <= max_token_num (:451-475). Otherwise: symmetric-memory Triton (:476-502), then the unfused path (R/layers/layernorm.py:229-235).

Inside `IrisAllReduceResidualRMSNorm.fused` (K/iris.py:1205-1283), in order:

1. Row-owned Lamport kernel. Used whenever `_row_owned` exists, in windows of 128 rows (K/iris.py:1260-1276, window at :1263). Requires cdna4, world 4 or 8, width % 16 == 0, 2048 <= width <= 16384 (K/_iris/residual_rmsnorm.py:61-76). For hidden 6144, BF16, TP4/TP8 on cdna4 this is always taken, so the sentinel path is not reached.
2. Sentinel Lamport (K/iris.py:1285-1351). Only when row-owned is absent. Needs cdna4, world == global world, BF16, hidden % 8 == 0, numel <= min(max_token_num, 16) * hidden (`_LAMPORT_MAX_ROWS = 16`, K/iris.py:53; `_prepare_lamport` at :1110-1131). Its FP32 sum (`OUTPUT_FP32=True`, :1334) is then rounded in a separate residual+norm launch (`iris_residual_rmsnorm_rows`, :1337).
3. Staged pull with two device barriers (K/iris.py:1351-1384).

Quantized variant (K/allreduce_fusion.py:200-213): used when `quantized_allreduce_selected(rows)` (R/distributed/comm_ops.py:775-790), i.e. allreduce_quantization != "none" and rows > comm_fusion_max_num_tokens. Requires cdna4 (K/iris.py:769).

Gating: R/distributed/comm_manager.py:764-815. Auto-enabled on AMD single-node with attention TP and no attention DP (R/utils/server_args.py:2747-2760). comm_fusion_max_num_tokens defaults to 2048 (R/utils/server_args.py:1109). allreduce_quantization defaults to "none" (:1114).

Plain all-reduce (AutoBackend, R/distributed/comm_backend/auto.py). Route at :321-355. Tensor path at :508-544 tries, in order: trtllm if armed; NCCL if `_iris_reaches` is false (:284-294); Iris symmetric if the producer owns the output; Iris if `IrisBackend.can_run` (R/distributed/comm_backend/iris.py:409-428); otherwise NCCL. The Iris window is `iris_all_reduce_max_bytes` (K/iris.py:167-184): 16 MiB for TP4/TP8 on cdna4 (K/iris.py:55-64), 512 KiB elsewhere.

Reduce-scatter is always NCCL on AMD unless batch-invariant: R/distributed/comm_backend/auto.py:1086-1089.

MoE combine: K/allreduce_fusion.py:318-393, K/iris.py:1157-1203. Same token bound as norm fusion. Caller fallback R/distributed/comm_manager.py:851-880.

### 2.2 Per-kernel protocol and geometry (hidden 6144, TP4/TP8, cdna4)

Row-owned Lamport fused residual + RMSNorm (K/_iris/residual_rmsnorm.py). Reduce-scatter to the row owner, then the owner broadcasts the reduced row to every rank.
- CHUNKS = 8, NUM_WARPS = 16, MAX_ROWS = 128 (:53-59). Grid (rows, CHUNKS+1) (:264). Per row: 8 chunk workgroups of 1024 threads, plus one normalize workgroup.
- Owner = row // ceil(rows/world) (:426-428).
- Chunk lane math: PAIRS = 3072, CHUNK = PAIRS / CHUNKS = 384 words (:423). `valid = index < CHUNK` (:430). **384 of 1024 lanes active per chunk WG (37.5%).** The static_assert at :424 requires CHUNK <= THREADS.
- Normalize WG: ELEMENTS_PER_THREAD = next_pow2(ceil(6144/1024)) = 8 (:284-286). BLOCK = 8192 columns, 6144 valid (75%).
- Owner poll: `buffer_load(..., cache=".cv")` on each peer's mailbox (:480-483). Empty marker is high half 0x8000 (:485). All peer loads are reissued each retry, then `_iris_subgroup_any` (:465-487).
- Owner restores its scatter markers with `cache=".wt"` (:506-508), then `WAIT_STORES()` (:511), then pushes the reduced chunk to every rank's gather mailbox.
- Reduction: FP32 sum in rank order (:493-503). The sum is rounded to BF16 once, at `reduced = _iris_sanitize_lamport_bf16x2(_iris_pack_bf16x2(...))` (:502), **before** the residual add.

Sentinel Lamport one-shot (K/_iris/all_reduce.py:2488-2582, launched K/iris.py:1322-1336, num_warps=1). Each WG moves 512 elements (64 lanes x 8). For hidden 6144: 12 WGs per row, all lanes active. Sum is FP32 rank order (:2561-2575). With `OUTPUT_FP32=True` it stores the unrounded sum.

Staged pull one-shot, fused RMSNorm path (K/iris.py:1357-1381, num_warps=8). Grid (num_tokens,) or persistent. BLOCK = 8192, 512 threads, 6144 active (75%).

Generic staged one-shot (K/_iris/all_reduce.py:681-770): BLOCK 2048, num_warps 4, two rotating slots (:188-193).

Staged two-shot, TP4/TP8 cdna4 (K/_iris/all_reduce.py:242-287, 1562-1815): num_warps 8, grid min(tiles, 84), reduce-scatter then all-gather in one kernel, EXIT_BARRIER=True (:281).

Producer pull one-shot (K/_iris/all_reduce.py:362-448): BLOCK 512, num_warps 1, grid min(numel/512, 84).

Lamport two-shot, TP4 BF16 (K/_iris/all_reduce.py:2864-2928; ProducerLamportTwoShot :3147-3312): TILE 128, num_warps 1. Reduce-scatter push, wait, FP32 sum, all-gather push, wait, clear. TP4 sums as (r0+r1)+(r2+r3). TP8 sums in rank order.

Push two-shot (K/_iris/all_reduce.py:3316-3388): grid 84, BLOCK 1024, num_warps 4.

Column all-gather (K/_iris/all_gather.py:278-402; launch and grid :142-180). block_words = 64 * num_warps * 4 = 256 words for one subgroup (:157). num_warps = 2 only for TP8 with shard >= 768 KiB (:213-224). TP4 always uses one subgroup. Grid min(ceil(local_words/block_words), 84). Each rank loads all peers' shards with `cache_modifier=PEER_PAYLOAD_LOAD_CACHE` (:360-375), stores full rows with `buffer_store` and no cache policy, then does a release-sys counter exchange (:388-402).

Quantized row-owned (K/_iris/quantized_residual_rmsnorm.py): NUM_WARPS 4, MAX_PROGRAMS 256 (:98-100). For width 6144, CHUNK = 2048, CHUNKS = 3, all 256 lanes active. Group size 32 or 128 (:81). Wire format int8 or FP8 E4M3 plus an FP32 scale per group.

### 2.3 Synchronization

- Lamport sentinel: a real BF16 value never equals the marker, because each value is sanitized (+0 on send, `_iris_sanitize_lamport_bf16`, K/_iris/all_reduce.py:773-777). Packed empty test is high half == 0x8000 (:876-886).
- Poll: `.cv` volatile loads of all peers in one batch, retried until none is empty (:857-887; residual_rmsnorm.py:465-487). Subgroup wait is `v_cmp` inline asm with `~{memory}` (:636-678).
- Reuse: consumer restores markers, `gl.barrier()`, then advances the stage counter (:2581-2582). NUM_STAGES = 3 (:2499, :2513). Counters are per 512-element tile.
- Epoch scheme (staged/pull): `ready_flags[block*WORLD + RANK]`, published with `atomic_add(sem="release", scope="sys")` (:1434, :1622). Peer wait compares `(seen - epoch) < 0` as int32 (:1251-1260), so it is wraparound-safe.
- Push two-shot: `atomic_xchg(release, sys)` to peers, `atomic_add(acquire, sys)` on own flags (:2462-2485).
- Memory wait (K/_iris/synchronization.py): gfx950 `wait_vmem` = `s_waitcnt vmcnt(0)` (:56).
- Buffer sizing: sentinel mailbox [NUM_STAGES, world, max_numel] BF16 filled with -2^31 (:522-531; residual_rmsnorm.py:91-98). Row-owned: scatter [world, ceil(128/world), width], gather [128, width] BF16 (residual_rmsnorm.py:89-95).

### 2.4 Cache policies

- `iris_arch_policy` (K/_iris/all_reduce.py:56-128), keyed by ArchVersion: (9,5) = gfx950 (CDNA4), (12,5) = gfx1250 (CDNA5). gfx950: `peer_payload_load=".cg"`, `peer_signal_store=".wt"`, `wait_vmem="vmcnt(0)"` (:92-100). gfx1250: empty strings (:104-110). Other arches raise ValueError (:126-127).
- Flag polls: `cache=".cv", volatile=True` (all_reduce.py:753-755, 1156-1162; residual_rmsnorm.py:480-483).
- Local mailbox resets and output stores: `.wt` (residual_rmsnorm.py:506-508; word_max.py:184-190; broadcast.py:182-211).
- Payload pulls: `.cg` (reduce_scatter.py:94-96; all_gather.py:372-375; quantized_residual_rmsnorm.py:518-519).
- No `sc0`, `sc1`, `nt`, `glc`, or `slc` literals in the communication tree. Policy is expressed only as `.cv/.cg/.wt`.
- Unguarded arch path: `iris_arch_policy()` is called on the generic all-reduce route. `_iris_reaches` (auto.py:284-294) and IrisBackend.can_run (iris.py:409-428) check only is_amd and mappability. On a gfx942 (MI300X), `create_iris_state` could raise ValueError from the policy lookup. I found no other layer that excludes it. Unverified, but worth a guard before MI300X runs.

### 2.5 Where all-gather and NCCL/RCCL remain on the AMD decode path

- `iris_pull_allgather_columns` is launched from IrisAllGather.run (all_gather.py:142; warmup :210). Reached from IrisBackend.all_gather (R/distributed/comm_backend/iris.py:616-645), AutoBackend.all_gather (auto.py:735-757, MULTIMEM route), and the ordered fold (auto.py:197-206). Also used by the LM-head gather (R/layers/logits_processor.py:1775) and R/layers/sampled_vocab_shard.py:70.
- The per-layer decode gather trigger is `needs_pre_attn_all_gather` (R/distributed/comm_manager.py:463-472): not query-sharded, layer_id > 0, attn TP > 1, and the previous layer's MLP is not an all-reduce layout. It is consumed at comm_manager.py:475 and :490. Model call sites: glm5.py:2072 and muse_spark.py:3575. MiniMax-M3 (R/models/minimax_m3.py) has no direct all_reduce/all_gather calls, so its comm is inherited from the layer helpers. **I did not trace which MiniMax layout takes the gather path, so the 17/33/66 gather calls per step cannot be attributed to a call site from this pass.**
- NCCL/RCCL on the AMD path: tuple all-reduce (auto.py:504-505); MAX/MIN ordered fold (auto.py:515-517); route NCCL (auto.py:520-521); tiered fallbacks (auto.py:537, :544); IrisBackend.all_reduce fallback (iris.py:455); IrisBackend.all_gather fallback (iris.py:645); RSAG fallbacks (auto.py:757, :761); reduce-scatter always NCCL (auto.py:1086-1089); `reduce_ordinary` past ORDINARY_MAX_BYTES {4: 4 MiB, 8: 16 MiB} (all_reduce.py:2049; iris.py:143-153).

### 2.6 Tuning comments and TODOs

- No TODO/FIXME in the communication tree.
- Measured tuning notes: iris.py:56-63 (CDNA4 window; TP2 staged loses to RCCL past 1.5 MiB). all_reduce.py:2032-2053 (one-shot wins at TP4 up to its window; 172-row bound; ORDINARY limits). all_gather.py:213, :218-220 ("Only TP8 was measured"). residual_rmsnorm.py:55-58 (assumes all chunk WGs are co-resident; at 128 rows that is up to 32 owned rows x 8 chunks per rank). auto.py:196-200 (NCCL row gather faster past one launch: 221 vs 778 us at TP4 MI350).
- quantized_residual_rmsnorm.py:33-40 assumes finite inputs.

## Part 3. Model

### 3.1 Inputs

From the brief, not re-measured:
- Row-owned fused AR+RMSNorm, MiniMax TP4 hidden 6144: 9-12 us at 32 rows, 16 us at 64, 20 us at 128. Two launches per layer, 60 layers.
- iris_pull_allgather_columns: 20.7 us, 17/33/66 calls per step at C4/C8/C16.
- NCCL: 34-47 us, 13 calls per step at C8/C16.

### 3.2 Hidden size and layer count

- MiniMax-M3, hidden 6144 and 60 layers come from the brief. The repo's MiniMaxM3Config (R/configs/minimax_m3_config.py:130+) does not set the text hidden size, so 6144 is not verified from the repo.
- GLM-5.3: the repo's `Glm53FlashTextConfig` (R/configs/glm53_flash_config.py:82-100) has class defaults hidden 4096, 45 layers, 64 heads, 288 routed experts. These are defaults, not a verified checkpoint. **Confirm against the target checkpoint's config.json.** GLM numbers below use hidden 4096 and 45 layers as an assumption.

### 3.3 Protocol model

Let M = rows x hidden x 2 bytes (BF16), W = TP.
- One-shot push (OS): each rank sends its whole partial to W-1 peers and sums locally. Per-link bytes = M. One sync round.
- Two-shot as implemented (TS): reduce-scatter to owners, then broadcast. Per-link bytes = 2M/W. Two sync rounds.
- Quantized (FP8 g128, int8 g32): bytes scale by (1 + 4/group)/2 = 0.516 and 0.5625. This ignores quantize/dequantize compute and scale exchange, so the gain is an upper bound.

MODEL:
- t_OS = F_OS + M/B + (W-1) M/H
- t_TS = F_TS + 2(M/W)/B + M/H
- Floor = 2(M/W)/B_spec (bandwidth only, zero latency)

Parameters: B = 62.6 GB/s per link per direction (fitted, 3.4). H = 5 TB/s effective local HBM (assumption). R_sync = 3.5 us per sync round (assumption). F_TS = 8.0 us, F_OS = 4.5 us (assumption, from R_sync plus launch residue).

### 3.4 Calibration

Fitting the row-owned kernel to the measured MiniMax TP4 points (3-point least squares on per-link bytes) gives fixed 8.0 us, slope 62.6 GB/s per link, residuals +1.1, -1.7, +0.6 us at 32/64/128 rows. The chosen parameters give 11.2, 14.4, 20.9 us against measured ~10, ~16, ~20. This is a fit on three points, not a validation, and the 64-row point is the weakest.

The fitted B (62.6) is about 0.8x the third-party 76.8 per direction and about 1.3x the MI300X usable 48 GB/s. It absorbs sync and kernel overhead, so it is not a link measurement.

### 3.5 Results, TP4 MiniMax (hidden 6144), us, MODEL

| rows | floor | OS BF16 | TS BF16 (as implemented) | OS FP8 g128 | TS FP8 g128 | best |
|---|---|---|---|---|---|---|
| 8 | 0.64 | 6.13 | 8.80 | 5.34 | 8.41 | OS FP8 |
| 16 | 1.28 | 7.76 | 9.61 | 6.18 | 8.83 | OS FP8 |
| 32 | 2.56 | 11.02 | 11.22 | 7.86 | 9.66 | OS FP8 |
| 64 | 5.12 | 17.53 | 14.44 | 11.22 | 11.32 | OS FP8 (tie with TS FP8) |
| 128 | 10.24 | 30.57 | 20.88 | 17.94 | 14.64 | TS FP8 |
| 256 | 20.48 | 56.64 | 33.75 | 31.38 | 21.28 | TS FP8 |

TP8 MiniMax, us, MODEL: 8 rows TS BF16 8.41 / OS BF16 6.21; 32 rows OS BF16 11.33 vs TS BF16 9.65; 64 rows TS BF16 11.30; 128 rows TS BF16 14.60; 256 rows TS BF16 21.19. TS FP8 at 256 rows 14.80.

GLM hidden 4096 (UNVERIFIED config), TP4, MODEL: 8 rows OS BF16 5.59 / TS BF16 8.54; 32 rows OS BF16 8.84 / TS BF16 10.15; 128 rows TS BF16 16.58; 256 rows TS BF16 25.17. TP8: 32 rows OS BF16 9.05 vs TS 9.10 (tie); 128 rows TS 12.40; 256 rows TS 16.79.

### 3.6 Off-optimal regions

- BF16 one-shot beats two-shot below about 34 rows at hidden 6144 on TP4 (408 KiB payload), and about 22 rows on TP8 (259 KiB). For hidden 4096: about 51 rows (TP4) and 32 rows (TP8).
- The current dispatch uses row-owned two-shot for every row count up to 128 on MiniMax, so by the model it is off-optimal at:
  - TP4, 8 rows: OS BF16 6.1 vs TS 8.8 us (gap 2.7 us). Largest gap.
  - TP4, 16 rows: OS BF16 7.8 vs TS 9.6 us (gap 1.9 us).
  - TP4, 32 rows: 11.0 vs 11.2 us, within model error.
  - TP8, 8 rows: OS BF16 6.21 vs TS 8.41 us (gap 2.2 us). TP8, 16 rows: 7.92 vs 8.82 us (gap 0.9 us). TP8 small rows are therefore a real gain too, not only TP4.
- Caveat: the 8-row number assumes the (W-1)M/H term is small, and neither that nor the sync constant is measured.
- Already optimal in the model: TP4 and TP8 at 64 rows and up with two-shot BF16. Switching BF16 to FP8 there saves 1 to 4 us but changes numerics (P4).

### 3.7 Floor

At 76.8 GB/s per direction per link, the two-shot BF16 bandwidth floor on TP4 is 0.6 us (8 rows) to 20.5 us (256 rows). The measured row-owned kernel is 20 us at 128 rows, about twice the floor, so about 10 us there is protocol and sync overhead. At 32 rows the floor is 2.6 us against about 10 us measured. The gap is mostly fixed sync and lane under-use, not link bandwidth.

## Part 4. Proposals (ranked)

Gains are per decode step, MiniMax, 60 layers, 2 launches per layer = 120 launches. Gain = (current - proposed) x calls, using MODEL values unless stated. None are measured.

### P1. One-shot BF16 for 8 to 16 rows (sentinel path, with a rounding fix)
- Where: K/iris.py:1260-1276 (row-owned preferred), K/iris.py:1285-1351 (sentinel, already exists), K/iris.py:53 (`_LAMPORT_MAX_ROWS = 16`).
- Gain: TP4 8 rows, 2.7 us per launch = 0.32 ms/step (120 launches). 16 rows, 1.9 us per launch = 0.23 ms/step. TP8 8 rows, 2.2 us per launch = 0.26 ms/step; TP8 16 rows, 0.9 us per launch = 0.11 ms/step. Model values only.
- Numerics: NOT bitwise today. The sentinel path keeps the FP32 sum and rounds after the residual add in a separate launch (K/iris.py:1334, :1337). Row-owned rounds to BF16 before the residual add (residual_rmsnorm.py:502). To keep row-owned bits, the sentinel path must round to BF16 first, then residual add and norm. That is a code change in the epilogue, not a routing change.
- Limit: sentinel only serves rows up to 16 (`_LAMPORT_MAX_ROWS`). Routing 32 rows to it needs a larger mailbox and is within model error anyway.
- Validate on GPU: bitwise diff of norm_out and residual_out, row-owned vs sentinel, at 8/16 rows, TP4 and TP8. Latency under graph replay.

### P2. Lane utilization of chunk WGs (CHUNKS / NUM_WARPS)
- Where: residual_rmsnorm.py:53 (CHUNKS = 8), :54 (NUM_WARPS = 16), :423 (CHUNK), :430 (valid mask).
- Current: 384 of 1024 lanes per chunk WG (37.5%). At 128 rows TP4 each rank owns 32 rows, so 32 x 8 = 256 chunk WGs spin-wait per rank (residual_rmsnorm.py:55-58).
- Options that keep the bf16 sum order (peer loop is rank order, :493-503, and is independent of CHUNKS):
  - CHUNKS = 3 with NUM_WARPS = 16: CHUNK = 1024, 100% lanes active, 3 chunk WGs per row. Passes `supported()` (6144 % 6 == 0; 2048 <= 6144 <= 6144).
  - CHUNKS = 12 with NUM_WARPS = 4: CHUNK = 256 = THREADS, 100% active, 12 WGs per row of 256 threads. Smaller WGs, easier co-residency at 128 rows.
- Gain: the kernel is mostly fixed sync (Part 3.7), so lane fill is a second-order effect. Estimate 0.5-2 us per launch from fewer spin-waiting WGs. That is 60-240 us/step, low confidence.
- Numerics: bitwise-preserving (sum order unchanged). Column partition changes only which lane holds a word.
- Risk: co-residency at 128 rows. The assumption at residual_rmsnorm.py:55-58 must still hold. CU count was not verified here, so it cannot be checked. A deadlock is possible if it fails.
- Validate: sweep (CHUNKS, NUM_WARPS) in {(8,16), (3,16), (12,4)} at 32/64/128 rows; bitwise diff vs current; deadlock check at 128 rows.

### P3. Remove the second launch on the sentinel path
- Where: K/iris.py:1322-1351 (sentinel one-shot) then :1337-1350 (`iris_residual_rmsnorm_rows`).
- Fusing residual+norm into the sentinel epilogue removes one launch per layer on the 8-16 row sentinel path. Estimate 2-4 us per launch (dispatch plus HBM round trip). Estimate only.
- Only applies to rows routed to sentinel (P1). Gain up to 0.25-0.5 ms/step if P1 lands, low confidence.
- Numerics: bitwise only if the BF16 round happens before the residual add, as in P1.

### P4. FP8/int8 one-shot payload for small rows
- Where: K/_iris/quantized_residual_rmsnorm.py (group 32/128, :81). Selection at K/allreduce_fusion.py:200-213 and R/distributed/comm_ops.py:775-790 (today only rows > comm_fusion_max_num_tokens).
- Model: OS FP8 saves 0.3 to 2 us per launch over OS BF16 at 8-64 rows, and about 3 us over TS BF16 at 8 rows on TP4.
- Gain: 0.4-0.8 ms/step at 8-32 rows, upper bound (quantize/dequantize cost not modeled).
- Numerics: NOT bitwise. Forbidden under `--numerics rl-bitwise` (docs/design/numerics.md:11-14). Keep behind `allreduce_quantization`.
- Validate: accuracy vs BF16 on the eval set, and latency with quantize cost included.

### P5. Column all-gather: find the redundant ones (largest measured cost per call)
- Where: K/_iris/all_gather.py:278-402; call sites R/distributed/comm_manager.py:463-490, glm5.py:2072.
- Brief: iris_pull_allgather_columns is 20.7 us per call, comparable to the whole row-owned AR+norm (10-20 us). At 17/33/66 calls per step (C4/C8/C16): 352 / 683 / 1366 us/step if all are on the decode critical path. That is the largest pool in the brief.
- The row-owned kernel's second phase already broadcasts each reduced row to every rank (residual_rmsnorm.py:514+). If a gather in decode follows a reduce-scatter whose output the row-owned kernel could have broadcast instead, the gather is redundant with it.
- Gain: unknown until the callers are traced. If half the calls are removable, about 170 / 340 / 680 us/step at C4/C8/C16. Upper bound, not estimate.
- Numerics: bitwise, since a gather only moves data and the reduction order does not change.
- Action: count gather calls per step by layout and by call site (needs a profiler trace). Do not remove without that.

### P6. NCCL/RCCL out of decode
- Where: reduce-scatter always NCCL (auto.py:1086-1089); tuple AR (auto.py:504-505); fallbacks (auto.py:537, :544; iris.py:455, :645). Iris reduce-scatter exists (K/_iris/reduce_scatter.py, pull-based) but is not wired to `AutoBackend.reduce_scatter`.
- Brief: 13 NCCL calls per step at 34-47 us = 440-610 us/step at C8/C16. If all are decode-path, replacing them with ~12-20 us Iris kernels (MODEL, TS BF16 at 32-128 rows) saves about 15-30 us per call, or 200-400 us/step.
- Numerics: an Iris reduce-scatter must match the NCCL reduction order to stay bitwise. Route only when batch-invariance is not required (auto.py:321-355).
- Risk: highest. The 13 calls are not attributed to a decode call site in this pass.

### P7. Normalize WG lanes (8192 vs 6144 columns)
- Where: residual_rmsnorm.py:284-286 (ELEMENTS_PER_THREAD = 8, BLOCK = 8192), :430 area.
- 25% of normalize lanes are idle at hidden 6144. Non-power-of-two BLOCK is not supported by the BlockedLayout use here.
- Gain: small, under 1-2 us per launch on the normalize WG.
- Numerics: the `gl.sum(total*total)` tree depends on BLOCK and layout, so changing it can change rounding. Not bitwise without a check.

### P8. Cache policy of remote stores
- Where: K/_iris/all_reduce.py:92-107 (gfx950 `peer_signal_store = ".wt"`), residual_rmsnorm.py:506-508 and :511 (WAIT_STORES before the gather push).
- I could not confirm what `.wt` lowers to on gfx950, or whether `s_waitcnt vmcnt(0)` gives system-scope visibility for it. The LLVM table was not reachable.
- Gain unknown. Do not change without a GPU test and the LLVM table.

### P9. XCD-aware placement
- No XCD-aware scheduling exists in K/_iris. MI355X has 8 XCDs (SPEC). Hardware round-robins workgroups across XCDs, so a row's 8 chunk WGs spread across XCDs and share no L2.
- Gain unknown; affects L2 hit rate of owner polls and gather reads. Profile L2 hits by XCD first.

### P10. Overlap all-reduce with the next GEMM
- docs/design/row-junction.md is NVIDIA-only (NVLink switch, multicast, CTA clusters). It does not map to MI355X as written. Its window/round design (`RowWindows`, `window_ready`) would need an Iris window signal per row block and a stream wait.
- Gain not bounded: the next-GEMM time is not in the brief.
- Numerics: that doc's bit-identity claim depends on the GEMM not splitting K differently per window. I did not check hipBLASLt for AMD.

## Ranking (expected gain per decode step, MiniMax, 60 layers)

| Rank | Proposal | Estimate | Bitwise | Confidence |
|---|---|---|---|---|
| 1 | P6 NCCL out of decode | 0.2-0.4 ms/step at C8/C16 | depends on reduction order | low (call sites not traced) |
| 2 | P5 Remove redundant column all-gathers | up to 0.35-0.7 ms/step at C8/C16 if half removable | yes | low (not traced) |
| 3 | P1 One-shot BF16 at 8-16 rows (with BF16 rounding fix) | 0.23-0.32 ms/step | yes, after the fix | medium (model) |
| 4 | P4 FP8 one-shot small rows | 0.4-0.8 ms/step, upper bound | NO; forbidden under rl-bitwise | medium |
| 5 | P2 CHUNKS/NUM_WARPS lane fill | 0.06-0.24 ms/step | yes | low |
| 6 | P3 Fuse residual+norm into sentinel | up to 0.25-0.5 ms/step if P1 lands | yes, after P1 fix | low |
| 7 | P7 Normalize lanes | small | no, without a check | low |
| 8 | P8 Remote store cache policy | unknown | yes if visibility holds | low |
| 9 | P9 XCD placement | unknown | yes | low |
| 10 | P10 Row-junction overlap | not bounded | depends on GEMM K order | low, NVIDIA design |

Two items do not need a GPU and should go first:
- P1 correction: the sentinel path rounds after the residual add, and row-owned rounds before. Fixing this is a prerequisite for any routing change.
- Arch guard: `iris_arch_policy()` on the generic route (K/_iris/all_reduce.py:126-127) for gfx942.

## Open items (block the numbers above)

1. Decode call sites for the 17/33/66 all-gathers and 13 NCCL calls. Needed for P5 and P6. Not traced here.
2. MiniMax hidden 6144 and 60 layers are from the brief; the repo does not set them.
3. GLM-5.3 hidden 4096 and 45 layers are class defaults, not a checkpoint.
4. No system-scope atomic, fence, or remote-store latency found in any source. The 8 us fixed sync cost is fitted.
5. B = 62.6 GB/s is fitted to row-owned data.
6. `.wt` lowering on gfx950 is unverified.
7. Model assumptions (H = 5 TB/s, R_sync = 3.5 us, CU count) are not measured.

## GPU validation plan (later)

1. Microbench row-owned, sentinel one-shot, and staged pull at rows 8/16/32/64/128, TP4 and TP8, hidden 6144 and 4096, under graph replay.
2. Bitwise: compare norm_out and residual_out across kernels at each row count. Zero diff required for any change claimed bitwise (P1, P2, P3, P5).
3. Sweep (CHUNKS, NUM_WARPS) (P2) and check for deadlock at 128 rows.
4. Count all-gather and NCCL calls per decode step by layout and call site from a profiler trace (P5, P6).
5. Replay the MiniMax and GLM decode graphs with each change and compare tokens under rl-bitwise.
