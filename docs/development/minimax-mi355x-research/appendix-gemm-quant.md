> **Working notes, partly superseded.** The "unexplained outliers" section asks whether the iris stalls recur in steady decode; the [profile analysis](02-decode-profile-analysis.md) answers it from step-time arithmetic (they do not, most likely a capture-window effect). The GEMM sections assumed no MiniMax tile tables exist; they exist on the user's tuning branches (see candidate D). The quantizer and elementwise source traces (`fp8.py:382`, `minimax_m3.py:200`, `block.py:353`) are accurate.

# MiniMax M3.1 Flash decode on MI355X (gfx950, TP4): GEMM, quantize, elementwise analysis

## Scope and sources

- Measured data: rank0 steady window of the c16 decode trace,
  `/c/work/art/prof_decode/minimax-mi355x-profile-49545807663/decode-wait-c16-r0-proton/traces/1797340608.488105-TP0-DECODE.proton.chrome_trace`.
  The run is 4 forwards x 60 layers = 240 layer-passes (`gluon_msa_nvfp4_decode_scores` count = 240).
- Kernel totals: `.../decode-wait-c16-r0-proton/kernel-summary.json` (sums over 4 TP ranks).
- Code: `/c/work/ts2`, read only.
- **Gap:** the MiniMax N/K dimensions are not in the repo or the artifacts. The HF config and weights live under `/share_nfs`, which is not mounted here, and `transformers` is not installed. The only firm dimension is hidden = 6144, from the `test_gluon_minimax_mxfp8.py` tp4 fixture. Every roofline below states its assumption. To get exact shapes, run one server step with `ShapeCapture` (recorded in `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py`, inside `mm()`) or read `config.json` on the model host.

## Per-layer sequence (one MoE layer, rank0, c16, measured)

The steady window below spans 423.7 us over 26 kernels, and the kernel durations sum to the span (no idle gaps).

| # | Kernel | us | Source of the launch |
|---|---|---|---|
| 1 | `gluon_quantize_fp8_group32_ue8m0_gfx950` | 4.7 | `fp8.py:382` via `_apply_block`, input of QKV |
| 2 | `gluon_mm_mxfp8_decode_gfx950` | 33.1 | QKV(+index) `minimax_m3.py:550` |
| 3 | `_gqa_prologue` x2, `_store_index_k`, `gluon_msa_nvfp4_decode_scores` 66.8, `_dsa_logits_topk` 19.5, `_sparse_decode` 29.8, `_merge_decode` 4.4 | ~150 | attention and indexer |
| 4 | `gluon_quantize_fp8_group32_ue8m0_gfx950` | 4.2 | `fp8.py:382`, input of o_proj |
| 5 | `gluon_mm_mxfp8_decode_gfx950` | 21.3 | o_proj `minimax_m3.py:570` |
| 6 | `iris_lamport_residual_rmsnorm` (A) | 18.2 | all-reduce + residual + norm after attention |
| 7 | `vectorized_elementwise_kernel<4, bfloat16->float32 copy>` | 5.0 | `minimax_m3.py:200` `hidden_states.to(torch.float32)` |
| 8 | Cijk hipBLASLt GEMM (router) | 11.1 | `minimax_m3.py:200` router `self.gate` |
| 9 | `gluon_sigmoid_bias_topk`, `moe_apply_prep`, `moe_apply_stage1` 75.5, `stage2` 34.7, `combine` 4.6 | ~125 | MoE experts |
| 10 | `gluon_quantize_fp8_group32_ue8m0_gfx950` | 4.7 | `fp8.py:382`, input of shared gate_up |
| 11 | `gluon_mm_mxfp8_decode_gfx950` | 20.7 | shared gate_up via `mlp.py:213` |
| 12 | `_swiglu_oai_kernel` | 4.4 | `activation.py:187` to `triton.py:703` |
| 13 | `gluon_quantize_fp8_group32_ue8m0_gfx950` | 4.4 | `fp8.py:382`, input of shared down (reached via `fp8.py:431`) |
| 14 | `gluon_mm_mxfp8_decode_gfx950` | 9.8 | shared down via `mlp.py:216` |
| 15 | `vectorized_elementwise_kernel<8, CUDAFunctor_add<bf16>>` | 4.5 | `block.py:353` `torch.add(routed_output, shared_output, out=out)` |
| 16 | `iris_lamport_residual_rmsnorm` (B) | 20.2 | all-reduce + residual + norm feeding the next layer (`decoder_layer.py:147`) |

Notes on the table:

- Quantize count: exactly 4 per layer, one before each of the four MXFP8 linears. Each `quantize_fp8` call is one launch of about 4.5 us, which is a launch floor. The input is M x K = 128 x 6144 = 3072 groups of 32, so the grid is 12 CTAs of 256 groups.
- Elementwise count: I confirmed 2 per MoE layer-pass, items 7 and 15. The third one from the brief, `elementwise_kernel_manual_unroll<128,4>` `direct_copy` at 5.6 us with 0.63 launches per layer-pass, does not occur in this window. Its origin is unattributed.
- MoE layer-passes: `gluon_mxfp4_a4w4_moe_apply_stage1` count is 228 = 57 MoE layers x 4 forwards, so 3 layers per forward are dense (12 of 240 layer-passes). The `_swiglu_oai_kernel` count is 260 and the `CUDAFunctor_add` count is 240, so the layer mix is not perfectly consistent across launches.
- Quantize total is 1060 per rank in the trace versus 960 expected (240 layer-passes x 4). The ~100 extra mm and quantize launches are not from the target layer stack, most likely the DSpark draft model. Unverified.

## Source trace for the 4 quantize launches (exact)

The launch chain is the same for all four linears:

1. `Fp8LinearMethod.apply` (`python/tokenspeed/runtime/layers/dense/fp8.py:433`) calls `_apply_block` (`fp8.py:331`).
2. MiniMax never calls `prepare_fp8_linear_weight_scales` (`fp8.py:513`), so `self.prepared_weight_scales` is None. That skips the prepacked branch at `fp8.py:336`. `decode_weight` is also None, so `decode_B` is None at `fp8.py:402`.
3. `scale_encoding` is `"ue8m0"` (weight scales are uint8). The `layout` expression at `fp8.py:366` returns `"k_major"`, so `layout != "online"` at `fp8.py:379` is true.
4. `quantize_fp8(..., granularity="token_group", group_size=32, scale_encoding="ue8m0")` at `fp8.py:382`. This dispatches through `tokenspeed-kernel/python/tokenspeed_kernel/ops/quantization/gluon.py:48-91` to `launch_gluon_quantize_fp8_group32_ue8m0_gfx950` (`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/quantization.py:97`).
5. `mm()` then receives `A_scales`, so the online-quantize branch in `gemm/__init__.py` (around line 302) does not run a second quantize.

Who calls it: QKV via `minimax_m3.py:550`, o_proj via `minimax_m3.py:570`, shared gate_up via `mlp.py:213-214` (`apply_on_rows`), shared down via `mlp.py:216` to `fp8.py:410` `apply_with_activation`. That method only takes the producer-quantized path for `SiluAndMul`, and MiniMax uses `SwigluOAI` (`minimax_m3.py:632`), so it falls back to `self.apply(layer, activation(x))` at `fp8.py:431`.

## Source trace for the elementwise launches (exact)

- Item 7, bf16 to fp32 cast: `python/tokenspeed/runtime/models/minimax_m3.py:200`, `self.gate(hidden_states.to(torch.float32))`. The DSv3 router GEMM is gated by `is_hopper_plus` (`tokenspeed-kernel/python/tokenspeed_kernel/platform.py:222`), which is NVIDIA-only, so AMD always takes this path.
- Item 15, bf16 add: `python/tokenspeed/runtime/layers/moe/block.py:353`. The deferred finalize that would fuse this is gated by `supports_deferred_cuda_finalize` (`layers/moe/expert.py:894`), which requires `is_nvidia`. So on AMD the code falls through to the explicit `torch.add(..., out=out)`.
- The silu kernel for shared down is `_swiglu_oai_kernel` (`tokenspeed-kernel/python/tokenspeed_kernel/ops/activation/triton.py:671-699`). It writes `out` with the input dtype, so the activation is rounded to bf16 before any quantize.

## Config selection for the MiniMax GEMMs

- `_DECODE_CONFIGS` (`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py:1104`) has no MiniMax key. Its keys are (N,K) pairs for other models, and the only K=6144 entry is (25600, 6144).
- `_PRESHUFFLED_DECODE_CONFIGS` (`decode.py:1225`) has no MiniMax key either, so `decode_B` stays None.
- So all four MiniMax GEMMs take `_heuristic_config` (`decode.py:1205-1217`): BLOCK_K=128, `_HEURISTIC_TILES` (`decode.py:1194`), NUM_XCDS=8, and split-K only while `tiles * split < _MIN_PROGRAMS` where `_MIN_PROGRAMS = 128` (`decode.py:1202`).
- Consequence: at N=6144 and M=64 or 128, tiles = 192 >= 128, so split-K is never used and the grid is 192 WGs on 256 CUs (75% fill).

## Roofline and grid analysis (rank0, c16, measured)

Assumptions: the weight is FP8 (1 B/elt), BW = 5.5 TB/s achievable, and the time for N x K bytes is N*K / 5.5e12. The true N for each GEMM is not in the artifacts, so the table reports the bytes the measured time would imply at full bandwidth. Any plausible TP4 MiniMax weight is far smaller than that.

| GEMM | M (C16) | measured us | implied bytes at 5.5 TB/s | Verdict |
|---|---|---|---|---|
| QKV(+index) | 128 | 33.1 | 182 MB | Latency/grid bound, not BW bound |
| o_proj | 128 | 21.3 | 117 MB | Latency/grid bound |
| shared gate_up | 128 | 20.7 | 114 MB | Latency/grid bound |
| shared down | 128 | 9.8 | 54 MB | Likely latency bound (small N) |

Grid fill for K=6144 with the heuristic (M=32/64/128 map to BM=32/32/64). The table is computed from the heuristic formula and is not a measured configuration:

| M | N | BM x BN | tiles | split | WGs | CU fill (of 256) | bytes per WG |
|---|---|---|---|---|---|---|---|
| 32 | 1024 | 32 x 32 | 32 | 4 | 128 | 50% | 48 KB |
| 32 | 2048 | 32 x 32 | 64 | 2 | 128 | 50% | 96 KB |
| 32 | 6144 | 32 x 32 | 192 | 1 | 192 | 75% | 192 KB |
| 64 | 6144 | 32 x 64 | 192 | 1 | 192 | 75% | 384 KB |
| 128 | 6144 | 64 x 64 | 192 | 1 | 192 | 75% | 384 KB |

Model: measured times track per-WG bytes divided by a per-WG streaming rate. The N=6144, M=128 case streams 384 KB per WG in about 21 us, roughly 18 KB/us per WG. Four-deep buffers hold 64 KB in flight per WG, and Little's law needs about 43 KB in flight per CU to saturate 5.5 TB/s. So the kernel is limited by how many CUs stream, not by aggregate HBM: 192 WGs at ~20 KB/us gives about 4 TB/s, and the unused 64 CUs are wasted. This model is an inference and has not been measured.

Warps: at M=32 the heuristic uses WARPS 1x2, so each WG runs 2 waves on a 4-SIMD CU. Half the SIMDs idle. This is a hypothesis to test, not a measurement.

## Per-forward denominator

Rank0 steady decode is about 31 ms per forward. This is 4 forwards, 240 layer-passes, and excludes the 6 iris outliers (below). The GEMMs total about 85 us per layer, about 5.1 ms per forward. The fusion savings below are shown per forward, 60 layers, 57 MoE layers.

## Unexplained outliers (check first)

- `iris_lamport_residual_rmsnorm` has 480 launches in the rank0 window. Six of them take 10 to 25.6 ms each, totalling 106 ms of the 231 ms window. The other 474 have a median of 17.9 us and a mean of 18.2 us, which matches the brief's "10-20 us steady".
- If those six stalls recur in steady decode, they are about 26 ms per forward, which is larger than all the fusions below combined. They are probably peer-wait stalls in the Lamport spin loop, or warmup or capture effects. Check whether the same stalls appear on the other three ranks and in the warmup portion of the trace before trusting either reading.

## Findings, ranked by expected end-to-end gain per forward

### 1. GEMM grid fill: MiniMax shapes fall to a heuristic that under-fills 256 CUs (est. 5 to 10%, unverified)

- Change `_MIN_PROGRAMS` from 128 to 256 at `decode.py:1202` so split-K engages when the grid is below the CU count. For N=6144 and 192 tiles, split=2 gives 384 WGs (1.5 waves, not ideal) and split=4 gives 768 WGs (3 waves). Balanced choices need a sweep.
- Add MiniMax entries to `_DECODE_CONFIGS` (`decode.py:1104`) and `_PRESHUFFLED_DECODE_CONFIGS` (`decode.py:1225`) after measuring. Current cost is 4 GEMMs at about 85 us per layer.
- Estimate: if the four GEMMs drop about 30%, that saves about 25 us per layer, or 1.5 ms per forward.
- Files: `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py` (lines 1104, 1202, 1205-1217, 1225).
- Split-K cost, for the arithmetic: partials at M=128, N=6144 are 2 x split x 128 x 6144 x 4 B. Split 2 is 12.6 MB (2.3 us at 5.5 TB/s). Split 4 is 25.2 MB (4.6 us). Prefer extra N tiles over split when the tile count already reaches 256.
- Numerics: split-K sums partials in split order, so it is deterministic. Output differs from the split=1 result by FP32 summation order only. Check against the existing reference tests.
- CPU test: none possible for timing. Correctness: run `test/amd/gfx950/ops/gemm/test_gluon_mxfp8_decode_gfx950.py` with MiniMax (N,K) added to the parametrization. GPU only.

### 2. Fuse shared gate_up + SwigluOAI + group-32 quantize into one launch (est. 1.4%, numerics risk)

- Today: `mm` (20.7 us) then `_swiglu_oai_kernel` (4.4 us, `tokenspeed-kernel/python/tokenspeed_kernel/ops/activation/triton.py:671-703`) then `quantize` (4.4 us), for each of the 57 MoE layers. Call sites: `python/tokenspeed/runtime/layers/mlp.py:211-216` and `layers/activation.py:187`.
- Existing: `launch_gluon_mm_mxfp8_decode_swiglu_gfx950` (`decode.py:1488`) already emits group-32 E4M3 codes and UE8M0 scales from a gate/up GEMM, with the gate and up rows interleaved per 64 columns (`_swiglu_weight_rows`, `decode.py:340`). No weight rewrite is needed. It is registered in `tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/gluon.py:830-848`.
- Blocker 1: the in-kernel epilogue computes `silu(gate)*up` (`decode.py:936-985`, `gate * (1/(1+exp(-gate))) * up`). MiniMax needs SwigluOAI, `gate*sigmoid(alpha*gate)*(up+1)`, with `alpha=config.swiglu_alpha` and up clamped to `[-limit, limit]`. A new constexpr variant is required.
- Blocker 2: `_SWIGLU_DECODE_CONFIGS` (`decode.py:1454`) has only the DeepSeek (1152, 5120) shape. MiniMax needs its own entries.
- Numerics: the unfused reference is `tl.sigmoid` on fp32 gate, then bf16 store, then quantize the bf16 tensor. The fused epilogue must round `h` to bf16 before the amax (as `decode.py:961-963` does for silu). The sigmoid lowering may differ from `tl.sigmoid` in the last fp32 bit, which can flip a bf16 rounding. Bitwise equality is not guaranteed by construction.
- Estimate: removes swiglu 4.4 us and quantize 4.4 us per MoE layer, 0.50 ms per forward, minus about 0.06 ms epilogue cost, net about 0.44 ms.
- CPU test: the epilogue math can be checked in torch fp32 against `swiglu_oai` (`activation.py:174-187`). Bitwise equality over all bf16 gate values times representative up values needs the GPU.

### 3. Router: fp32 cast plus hipBLASLt GEMM at 16 us per MoE layer (est. 2.2%, unverified)

- The cast is `minimax_m3.py:200`, `self.gate(hidden_states.to(torch.float32))`, a 4.96 us `bfloat16->float32` copy, run for each of 57 MoE layers. The gate has FP32 params (`minimax_m3.py:113`), so the GEMM is fp32 and the cast is needed in the current design.
- The DSv3 router GEMM (`minimax_m3.py:194`) is gated on `is_hopper_plus` (`platform.py:222`), which is NVIDIA-only.
- The hipBLASLt Cijk kernel (MT16x16x256, 11 us, 228 calls, one per MoE layer-pass) is the router GEMM. Its N and K are not recorded here.
- Options: (a) a small fp32 router kernel that converts bf16 to fp32 in registers and drops the cast. The conversion is exact, so this is bitwise identical. (b) Use the DSv3 router GEMM path on AMD if its numerics match.
- Estimate: cast 0.28 ms per forward. GEMM 11 us down to about 4 us, 0.40 ms per forward. Total about 0.68 ms.
- CPU test: torch fp32 reference `hidden.float() @ W.T`, compared bitwise to the kernel output on GPU.

### 4. Lamport epilogue emits group-32 UE8M0 FP8 (est. 1.3%, exactness risk)

- Today: quantize launches #1 (QKV input, all 60 layers) and #10 (shared gate_up input, 57 MoE layers) are each 4.5 us. Both read a normalized bf16 row that `iris_lamport_residual_rmsnorm` already wrote.
- Existing: the Lamport kernel has a per-128 FP32 FP8 epilogue (`tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/_iris/residual_rmsnorm.py:320-321`, `_iris_fp8_group_quantize` at 528-547). It is not MXFP8 group-32 UE8M0, so MiniMax cannot use it as is.
- Change: add an UE8M0 group-32 mode (a SCALE_GROUP constexpr, and an exponent-byte output as in `quantization.py:80-94`). The bf16 norm output is quantized in the same kernel. Consumers: `decoder_layer.py:147` (`input_reduce_norm`) for the next layer's QKV, and the post-attention norm for shared gate_up. `Fp8LinearMethod._apply_block` (`dense/fp8.py:331`) already accepts E4M3 codes plus uint8 scales with `block_scale` set (the non-prepared branch skips quantize at `fp8.py:379`), so the GEMM side needs no change.
- Bitwise requirement: the epilogue must quantize the bf16-rounded norm value, not the fp32 value, because the standalone quantizer reads bf16.
- Estimate: removes 2 quantize launches, about 0.52 ms per forward, minus about 0.1 ms for the extra epilogue work, net about 0.4 ms.
- Risk: a 32-wide amax reduction inside a kernel tuned for 128-wide groups. Verify by comparing codes and scales bytewise against `launch_gluon_quantize_fp8_group32_ue8m0_gfx950` on GPU.
- CPU test: the exponent math is integer-only, so it can be checked on CPU against `quantize_fp8_ue8m0_groups` (`tokenspeed-kernel/python/tokenspeed_kernel/numerics/torch/quantization.py:70`). The fp8 cast rounding (`gl.float8e4nv`) and torch's `float8_e4m3fn` cast may differ on ties. That needs a GPU check.

### 5. Shared-expert add into the MoE combine (est. 0.8%, exact)

- `minimax_m3`'s MoE block ends in `torch.add(routed_output, shared_output, out=out)` at `layers/moe/block.py:353`, a 4.5 us bf16 add, 57 times per forward.
- `finalize_add_shared` is gated by `supports_deferred_cuda_finalize` (`layers/moe/expert.py:894`), which requires `is_nvidia`. On AMD the shared add is never fused.
- The AMD combine `gluon_mxfp4_a4w4_moe_apply_combine_gfx950` (`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/moe/mxfp4/mxfp4_gemm.py:2586`) has no `out_addend` trait. The shared rows are not in its `HAS_SHARED` path, since that fuses only the shared expert's own GEMM.
- Change: add an out_addend (or a shared-rows input) to the combine, then register `supports_out_addend` for the AMD plan (`tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/__init__.py:2812`).
- Exactness: `torch.add` on two bf16 tensors computes `bf16(f32(a) + f32(b))`. The kernel must round the routed sum to bf16 first, then add the shared bf16 in fp32, then round once. This is bitwise identical to the current path.
- Estimate: 4.5 us x 57 = 0.26 ms per forward.
- CPU test: a torch reference for the add is trivially bitwise. The combine itself needs GPU.

### 6. Quick wins to verify, not ranked by size

- BM=32 heuristic warps: test WARPS 2x2 instead of 1x2 at M=32, since a 2-wave WG leaves half the SIMDs idle.
- Non-temporal B loads: the weight is streamed once, so streaming cache hints on B could keep activation lines in L2. Only the preshuffled path loads B to registers, so this requires either a MiniMax preshuffle entry or a change to the LDS copy.

## Summary of per-forward savings

| Item | Per forward | % of ~31 ms | Confidence |
|---|---|---|---|
| 1. GEMM grid fill (split-K, tuned configs) | 1.5 ms | 5% | Low, needs measurement |
| 2. Shared gate_up + SwigluOAI + quantize fusion | 0.44 ms | 1.4% | Medium, numerics risk |
| 3a. Router cast removal | 0.28 ms | 0.9% | High, exact |
| 3b. Router GEMM replacement | 0.40 ms | 1.3% | Low, needs a kernel |
| 4. Lamport UE8M0 epilogue (2 quantizes) | 0.40 ms | 1.3% | Medium, bitwise risk |
| 5. Shared add into combine | 0.26 ms | 0.8% | High, exact |
| Outlier iris stalls, if steady | up to 26 ms | large | Check first |

## Open items

- The MiniMax N and K values for every GEMM. Get them from `config.json` on the model host, or add a one-step `ShapeCapture` dump in `mm()` (`tokenspeed-kernel/python/tokenspeed_kernel/ops/gemm/__init__.py`, around line 1000).
- The router GEMM's N and K, and what "MX" means in the Cijk kernel name for an fp32 router.
- Whether the 6 iris stalls recur on ranks 1 to 3 in steady decode.
- The 3rd elementwise launch from the brief (`direct_copy`, 0.63 per layer-pass) is not in the steady window. The ~100 surplus quantize and mm launches per rank versus 240 layer-passes are probably the DSpark draft model. Unverified.
