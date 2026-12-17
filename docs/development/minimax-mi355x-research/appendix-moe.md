> **Working notes, partly superseded.** Model dimensions here are provisional (from a search snippet of the published config; the file could not be fetched). The roofline discussion in section 2 is therefore inconclusive, as it says. Finding 1 (shared-expert GEMM tiles) overlaps candidate D in [kernel findings](03-kernel-findings.md), where the tile tables already measured on the tuning branches are the better starting point. Findings 3-6 are candidates I did not implement.

# MiniMax M3.1 Flash, gfx950 A4W4 MoE decode: analysis

Scope: read-only review of `/c/work/ts2` (branch `minimax-mi355x-static-research-dec17`). No GPU, no torch. All timings are the user's Actions profile (run 49545807663, rank 0). Roofline values are my arithmetic.

## 0. Confidence and caveats (read first)

- **Model dims are not verified in the repo.** `python/tokenspeed/runtime/models/minimax_m3.py` and `minimax_m3_config.py` read dims from a HF `text_config` (`MiniMaxM3VLTextConfig` from an external `transformers` package, not installed here). The only in-repo values are test fixtures (`test/runtime/models/test_minimax_m3.py:43-54`, hidden 128, 8 experts, top-k 4, tiny). The M3.1 recipe (`docs/recipes/minimax-m3-1.md`, `docs/.vitepress/theme/recipes.ts:786-815`) names only the checkpoint.
- A WebSearch snippet of the HF `config.json` gave: hidden 6144, 60 layers (first 3 dense), 128 routed experts, top-k 4, expert intermediate 3072, one shared expert of intermediate 3072, dense FFN 12288. A direct HF fetch was denied, so this is **provisional**. I use it below. Under TP4 on the intermediate dim, each rank holds I = 768.
- Sharding: the M3.1 recipe uses `--tensor-parallel-size 4` with no EP flag, so `moe_ep=1` and `moe_tp=4` (`server_args.py:1855-1857`, `expert.py:577`, `expert.py:731`). Experts are TP-sharded on I, not EP-sharded.
- **The measured times cannot be reconciled with uniform routing under these dims** (section 2). That is the most important open question, and it changes how much headroom exists in stage1/stage2.

## 1. Code map (what actually runs for M3 at C4/C8/C16)

| Piece | Location |
|---|---|
| MoE block / fusion flags | `python/tokenspeed/runtime/models/minimax_m3.py:184` `fusions=(MoEBlockFusion.FINALIZE_ADD_SHARED,)` only |
| Router (FP32 gate, FP32 cast each layer) | `minimax_m3.py:116-122` (`params_dtype=torch.float32`), `minimax_m3.py:200` (`hidden_states.to(torch.float32)`) |
| Fused-router eligibility | `layers/moe/block.py:99-109` (`ROUTER_TOPK` and `SHARED_EXPERT_IN_ROUTED` flags); DeepSeek V3 and GLM-5.3 set both (`deepseek_v3.py:452-453`, `glm53_flash.py:493-494`) |
| Shared-expert fusion gate | `layers/moe/block.py` ~170-188 (requires `Mxfp4LinearMethod` for shared gate_up and down) |
| Sigmoid-bias top-k gate | `layers/moe/topk.py:381-396` (`uses_sigmoid_bias_topk`) |
| Padded rows masked to -1 | `layers/moe/topk.py:252-257`; the only caller that passes a live-row count is `models/kimi_k3.py:4283` (M3 passes nothing) |
| A4W4 host launch | `ops/gfx950/moe/mxfp4/mxfp4_gemm.py:3203` `launch_gluon_mxfp4_a4w4_moe_apply_gfx950`; decode branch ~3327-3385 |
| Prep / grouping | `_run_grouped_prep` `mxfp4_gemm.py:3388` (grid `quant_programs + 1`, line 3401); grouping kernel `_group_routes_one_program` `:414`; prep kernel `gluon_mxfp4_a4w4_moe_apply_prep_gfx950` `:823` |
| Decode stage-1 launch | `_run_decode_stage1` `mxfp4_gemm.py:3534`. Resident branch `:3555`; streamed branch (used for M3) calls the **block** stage-1 kernel `gluon_mxfp4_a4w4_moe_apply_stage1_gfx950` (`:1126`) with grid `cdiv(total_rows, 16) * I/BLOCK_N` (~3576-3620), `NUM_XCDS=1` (`:3617`), `WEIGHT_CACHE=".cg"` |
| Decode stage-1 resident kernel | `gluon_mxfp4_a4w4_moe_apply_decode_stage1_gfx950` `:2183` (**not used for M3**, see below) |
| Decode stage-2 | `gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950` `:2436`; launch `_run_stage2` `:3733`, grid `num_groups * (N_CHUNK / BLOCK_N)` (`:3767-3768`) |
| Combine | `gluon_mxfp4_a4w4_moe_apply_combine_gfx950` `:2586`; launch `_run_combine` `:3853`, `combine_block_m = 4`, `combine_block_n = 512` (`:3869-3870`), grid `ceil(M/4) x H/512` |
| Config tables | `_CONFIGS` `:2714`; `_DECODE_CONFIG` `:2836`; `_DECODE_WIDE_RESIDENT_CONFIG` `:2846`; `_DECODE_STREAM_TINY_CONFIG` `:2861`; `_DECODE_STREAM_CONFIG` `:2862`; `_decode_config` `:2899`; `_use_decode_stages` `:2919` |
| Router kernel | `ops/gfx950/moe/router_sigmoid_topk.py` `gluon_router_sigmoid_bias_topk_gfx950` `:232`; `ROUTER_TOPK_MAX_TOKENS = 32` `:402`; `_launch_shape` `:419` |
| Shared expert | MXFP8 decode GEMM `ops/gfx950/gemm/mxfp8/decode.py` (`gluon_mm_mxfp8_decode_gfx950` `:457`, config table `_DECODE_CONFIGS` `:1104`, heuristic `_heuristic_config` `:1205`, `_MIN_PROGRAMS = 128` `:1202`) |

Path selection for M3 (H = 6144 > 4096):
- `_decode_config` (`:2899`) returns `_DECODE_STREAM_TINY_CONFIG` for R <= 256 routes (C4, C8) and `_DECODE_STREAM_CONFIG` for R = 512 (C16). The resident stage-1 kernel is only used for H <= 4096.
- `_use_decode_stages` (`:2919`) keeps the decode path while routes <= 5 x E = 640, so C4, C8 and C16 all use the decode stages.
- Decode stage-2 is used (`_run_stage2`, `:3767`). Stage-1 is the streamed block kernel, not `decode_stage1`.

The kernel names in the task text (`gluon_mxfp4_a4w4_moe_apply_{prep,stage1,decode_stage2,combine}_gfx950`) are all in `ops/gfx950/moe/mxfp4/mxfp4_gemm.py` (3891 lines), not in `ops/gfx950/moe/` directly.

## 2. Roofline

Per rank (TP4, I = 768, H = 6144, E = 128, top-k 4), MXFP4 = 0.5 B/elt + 1 scale byte per 32:
- Per expert W13 (gate+up): 5.014 MB. W2 (down): 2.507 MB. Total 7.52 MB.
- Expected distinct experts touched, M tokens x 4 routes: uniform (C4/C8/C16) = 81.1 / 110.8 / 125.7. Zipf s=1 = 51.6 / 74.9 / 99.4.
- Roofline at 5.8 TB/s (midpoint of achievable 5.5-6.0):

| C | distinct (uniform / Zipf s=1) | s1 roof uniform / Zipf | s2 roof uniform / Zipf | measured s1 / s2 | roof/measured s1 (uniform / Zipf) | roof/measured s2 (uniform / Zipf) |
|---|---|---|---|---|---|---|
| 4 | 81 / 52 | 70 / 45 us | 35 / 22 us | 35.8 / 18.2 | 196% / 125% | 192% / 123% |
| 8 | 111 / 75 | 96 / 65 us | 48 / 32 us | 49.1 / 24.4 | 195% / 132% | 196% / 133% |
| 16 | 126 / 99 | 109 / 86 us | 54 / 43 us | 73.1 / 33.5 | 149% / 117% | 162% / 128% |

Reading this table:
- **Uniform routing is physically impossible at C4 and C8.** The measured times would imply about 11 TB/s effective, above the 8 TB/s peak. Under uniform routing with these dims, the measured kernels are faster than HBM allows.
- **Zipf s=1 is also too uniform.** The measured times still imply fewer distinct experts than Zipf s=1 gives. The physical upper bound from measured stage-1 time is <= 57 / 78 / 117 experts at 8 TB/s peak (<= 40 / 54 / 82 at 5.8 TB/s).
- Fitting a Zipf exponent to the measured time gives s ~ 1.2 (R=128: 41.6 experts; R=256: 56.7; R=512: 82.2). Under that fit, stage1 and stage2 are about 100% of HBM roofline. **This is circular**: the expert count was inferred from the time, not measured. Stage2 agreeing with stage1 is also not independent evidence, because the bytes ratio W13:W2 is 2:1 and the measured ratio is ~2:1.
- **Answer to "what fraction of roofline":** cannot be determined from the data I have. Either (a) routing is much more skewed than Zipf s=1, in which case stage1/stage2 are near roofline and headroom lies elsewhere; or (b) the dims or sharding I assumed are wrong (for example, a smaller I per rank).
- **Resolving it is cheap:** `routing.num_groups` (`mxfp4_gemm.py:3534` onward, device-side count of distinct routed experts) is the exact quantity. Log it on a few real C4/C8/C16 batches from the run. Also check the MI355X numbers in the README against this.

Shared expert (per rank, MXFP8 = 1 B/elt + 1 scale/32): gate_up 9.73 MB, down 4.87 MB, total 14.6 MB. Roofline 2.5 us at 5.8 TB/s. Measured gate_up 20 us and down 10 us give **~0.49 TB/s effective, about 8% of peak**. The shape-specific tables do not cover (1536,6144) or (6144,768) (`decode.py:1104-1200`, `_SWIGLU_DECODE_CONFIGS` `:1454`). They fall through to `_heuristic_config` (`:1205`), which was not tuned for these shapes.

Per-layer MoE-block sum from the user's numbers (C4, router mid 13.5 us): stage1 35.8 + stage2 18.2 + topk 4.4 + prep 4.4 + combine 4.6 + router 13.5 + swiglu 4.4 + shared quant/gemm/quant/gemm 39 (4.5 + 20 + 4.5 + 10) = **~124 us** of the ~300 us per layer. At C16 the routed stages are 73.1 + 33.5 instead of 35.8 + 18.2, giving ~177 us of ~420 us. The remainder (attention, etc.) is outside this scope. Across 57 MoE layers, the shared path including swiglu (43.4 us) is ~2.5 ms per step; the router ~0.8 ms per step.

## 3. Findings, ranked by expected end-to-end decode gain

Gains are per decode step (57 MoE layers). The per-layer baseline is ~300 us at C4 and ~420 us at C16 (60 layers).

### 1. Shared-expert path is ~12x off roofline (largest item)
- **Where:** shapes absent from `_DECODE_CONFIGS` (`ops/gfx950/gemm/mxfp8/decode.py:1104-1200`) and `_SWIGLU_DECODE_CONFIGS` (`:1454`); fallback `_heuristic_config` (`:1205-1218`, `_MIN_PROGRAMS = 128` at `:1202`). The swiglu fusion is available only via `_choose_swiglu_config` (`:1467`) and needs a table entry.
- **What:** add tuned entries for (N, K) = (1536, 6144) (gate_up) and (6144, 768) (down) at buckets 16/32/64/128. Sweep BLOCK_M/BLOCK_N/warps/NUM_BUFFERS/SPLIT_K on the GPU. Consider a `_SWIGLU_DECODE_CONFIGS` entry for (1536, 6144) to remove the separate `swiglu_oai` launch (4.4 us).
- **Gain:** current 30 us gemm + 4.4 us swiglu = 34.4 us. Target 2-3x the 2.5 us roofline floor, i.e. ~5-8 us total. Saving ~26-29 us per layer, so ~1.5-1.7 ms per step at C4 (~8-9% of the ~18 ms step, assuming 300 us x 60 layers). Conservatively, half of that is ~0.8 ms per step. Treat these as upper bounds: the tuned configs may not reach the floor.
- **Arithmetic:** 14.6 MB / 30 us = 0.49 TB/s. Each shape's tile count at M=32 with the heuristic: gate_up 48 tiles x split 4 = 192 programs; down 192 programs with only K = 6 k-tiles, so the K loop is too short to amortize prologue and epilogue.
- **Risk:** low for numerics if only tile sizes change. Split-K changes FP32 reduction order, so results differ at the ULP level. Test `tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_minimax_mxfp8.py`.
- **Validate:** GPU-only. rocprofv3 kernel time per config; numerics test; graph-replay timing at M = 32/64/128.

### 2. Padded CUDA-graph rows are routed through experts (no masking for M3)
- **Where:** `layers/moe/topk.py:252-257` masks ids to -1 only when `num_token_non_padded` is passed, and only `models/kimi_k3.py:4283` passes it. `minimax_m3.py` does not. Capture buckets 1, 2, 4, 8, 16, 32 requests x 8 = 8..256 tokens (sizes assumed from the task; I did not find the default list in the repo).
- **Cost:** padding routes add tiles and experts. Under uniform random routing, a request count of 3 (24 tokens) padded to bucket 32 raises distinct experts from 67.7 to 81.1 (+13.4), about +100 MB of weights per layer (about +17 us per layer at 5.8 TB/s, ~1 ms per step at that bucket). Averaged over 1 to 32 requests, about 23% of token rows are padding.
- **Caveat:** if padding rows carry identical or zero hidden states, they route to the same bias-ranked top-4 experts, so the true extra cost is at most a few experts, not 13. I did not verify what the padded rows contain.
- **Change:** pass a live-row count into the M3 MoE route (`topk.py` `num_token_non_padded`, mirroring `kimi_k3.py:4283`). Padding ids become -1 and the grouping skips them.
- **Gain:** 0 to ~1 ms per step depending on bucket and padding content. Largest for C4 buckets, where padding is 8 rows out of 32.
- **Risk:** low. Padding outputs are discarded. Confirm the fused-router path (`block.py:203-214`) still honors the mask.
- **Validate:** GPU. Live-row outputs must match bitwise with and without masking; count routed experts per bucket.

### 3. Fused router is unusable for M3 as configured, and the router costs ~13.5 us + 4.4 us per layer
- **Where:** `minimax_m3.py:184` passes only `FINALIZE_ADD_SHARED`; DeepSeek and GLM both set `ROUTER_TOPK` (`deepseek_v3.py:452`, `glm53_flash.py:493`). Three blockers:
  1. Fused router signature requires a BF16 gate (`ops/moe/gluon.py:671-672`); M3's gate is FP32 (`minimax_m3.py:121`).
  2. `ROUTER_TOPK_MAX_TOKENS = 32` (`router_sigmoid_topk.py:402`), so it covers C4 only, not C8 or C16.
  3. The fused router is the only launch that fills the prepared grouping buffers (`mxfp4_gemm.py:3267-3284`), so without it the prep launch (4.4 us) runs separately (`:3388`).
- **Also:** `minimax_m3.py:200` casts the hidden state to FP32 every layer, a separate launch before a hipBLASLt FP32 GEMM with 3.1 MB of weights (0.5 us roofline vs 11-16 us measured).
- **Change options:**
  - (a) Add an FP32-gate variant of `gluon_router_sigmoid_bias_topk_gfx950` (same structure, FP32 MFMA or FP32 FMA), so M3 keeps its numerics and can set `ROUTER_TOPK`. This is the one that preserves numerics.
  - (b) Store the gate as BF16 and accept logits rounded to BF16. This changes routing numerics; needs an accuracy eval before adoption.
- **Gain (C4 only):** removing router GEMM 13.5 + topk 4.4 + prep 4.4 and adding one fused launch of ~5 us saves ~17 us per layer at C4, ~1 ms per step at C4. C8 and C16 gain only the cast and maybe the prep fusion.
- **Risk:** (a) medium: new kernel; (b) high: numerics change.
- **Validate:** CPU-side, compare logits against a torch FP32 reference on a fixed seed (needs torch on a GPU/CPU box, not here). GPU-side, check the selected plan (`block.py` `router_topk_fused`) and the bitwise top-k ids on real batches.

### 4. Popular experts re-read W13 per 16-route tile in the streamed stage 1 (H=6144 path)
- **Where:** `_run_decode_stage1` streamed branch (`mxfp4_gemm.py:3576-3620`): grid = `cdiv(total_rows, 16) * I/BLOCK_N`, one program per 16-route tile, so an expert with n tiles reads its W13 n times. The code's own comment at `:2864-2868` says so for this path. `WEIGHT_CACHE = ".cg"` (`:3616`) and the `_DECODE_STREAM_*` configs (`:2861-2862`) are non-temporal, so the re-reads go to HBM, not L2.
- **Arithmetic (Zipf s=1 expected tiles):** extra W13 reads of 1, 3 and 10 expert-tiles per layer at C4, C8 and C16, i.e. 5, 15 and 50 MB. At 5.8 TB/s that is 0.9, 2.6 and 8.6 us per layer, ~0.5 ms per step at C16 in the worst case.
- **Change:** for experts with more than one tile, let the re-reads hit L2: switch to the default cache policy when more than one tile exists, or make one program loop over an expert's tiles (as the resident kernel does at `:2183`). The `.cg` choice exists because L2 retention measured slower at high block fill (`:2758-2766` comment); so measure before changing.
- **Gain:** up to ~0.5 ms per step at C16, smaller at C8. Uncertain: depends on routing skew and whether L2 captures the re-reads.
- **Risk:** medium. Validate with TCC hit rate (rocprofv3) and kernel time at C8/C16.

### 5. Combine is a separate 4.6 us launch; fuse it into stage 2
- **Where:** `_run_combine` `mxfp4_gemm.py:3853`, grid `ceil(M/4) x 12` (`:3869-3870`): 96 / 192 / 384 programs at C4 / C8 / C16, which under-fills 256 CUs at C4 (37%). Bytes are tiny (1.97 / 3.93 / 7.87 MB), so the 4.6 us is launch and tail, not bandwidth.
- **Change:** fuse the top-k reduction into stage 2 with a last-arriving-program counter (the pattern already used by the router, `router_sigmoid_topk.py` header, and by split-K GEMM, `mxfp8/decode.py:~900-935`). Deterministic order: the last program reads all slots in slot order, so results are unchanged.
- **Gain:** ~4.6 us per layer, ~0.26 ms per step at any C. Minus a small counter overhead.
- **Risk:** medium (new synchronization, counter reset). Counter must be zeroed per launch, as the router does.
- **Validate:** bitwise against the current combine on GPU. Test `test_gluon_mxfp4_a4w4_gfx950.py`.
- **Cheaper alternative (lower gain):** BLOCK_M 4 -> 1 (4x programs) or BLOCK_N 512 -> 256 (2x) to fill CUs. Unknown benefit; the kernel is probably launch-bound.

### 6. Shared-expert quantize (4.5 us x2) and prep can share one launch
- **Where:** the shared path runs its own quantize before gate_up (4.5 us) and between swiglu and down (4.5 us). The routed prep (`mxfp4_gemm.py:3388`, `:823`) already reads the same hidden rows.
- **Change:** emit the MXFP8 shared-expert input from the routed prep/quantize launch (one pass, two outputs). The second quantize is after swiglu, so only the first can merge with prep without a new fusion.
- **Gain:** ~4.5 us per layer, ~0.26 ms per step.
- **Risk:** low to medium (output layout changes; the MXFP8 format must match `decode.py` expectations).

### 7. Shared expert cannot be fused into the routed launch without changing its precision
- **Where:** `block.py` ~170-188 requires shared gate_up and down to be `Mxfp4LinearMethod`. M3's shared expert runs MXFP8 (the user's profile shows `gluon_mm_mxfp8_decode`). The fusion hook `fuse_gluon_mxfp4_a4w4_moe_shared_expert_gfx950` (`ops/moe/gluon.py:3091-3110`) needs MXFP4 shared weights, so it would requantize to FP4.
- **Geometry is fine:** I = 768 is a multiple of 128, which `_check_shared_expert` requires (`mxfp4_gemm.py:3074-3094`).
- **Gain if done:** removes all four shared launches and the 43.5 us per layer, ~2.5 ms per step. But it is a precision change, so only if the Quark checkpoint's shared expert is already MXFP4 or an accuracy eval accepts it.
- **Risk:** high (numerics). Not recommended until finding 1 is exhausted.

### 8. Minor: grid under-fill and tails
- Combine C4: 96 programs on 256 CUs (finding 5).
- Shared down: 192 programs, K = 6 k-tiles (finding 1).
- Prep: `quant_programs + 1` (`mxfp4_gemm.py:3401`) is ~97 programs at C16; the single grouping program runs `ceil(R / 256)` chunks at 4 waves (`_PREP_WARPS = 4`, `:123`). Using 8 warps would halve chunks at C16. Gain ~1 us per layer; needs a sweep.
- Stage 1 and stage 2 are well filled (>1000 programs at C4). Not a concern.

### 9. Things that look fine (checked, no change recommended)
- XCD remap: decode stages set `NUM_XCDS=1` (`:3617`) and the comment records a measured win over L2 sharing (`:2832-2840`).
- Stage-2 grid of 48 programs per group (`N_CHUNK / BLOCK_N`, `:3767`) keeps W2 reads in one wave per expert.
- Activation bytes per route are tiny at decode, so any L2 duplication across XCDs is negligible.

## 4. Suggested order of work and validation

1. **Measure distinct experts** (`routing.num_groups`) for real C4/C8/C16 batches. This decides whether stage1/2 are near roofline (then ignore findings 4 and most of 1-2 in favor of launch fusion) or the dims are wrong.
2. **Finding 1** (shared expert tuning): highest certain gain; GPU sweep, numerics test.
3. **Finding 2** (padded-row masking): low risk, zero-cost to implement.
4. **Finding 5 and 6** (combine and quantize fusion): ~0.5 ms per step together, moderate risk.
5. **Finding 3** (router fusion, C4 only): needs a kernel variant; preserve FP32.
6. **Finding 4** (streamed stage1 re-reads): only after measuring the skew in step 1.

No CPU validation is possible here (no torch, no GPU). Pure-Python helpers (`_decode_config` `:2899`, `_use_decode_stages` `:2919`, `_select_config` `:2776`, `_block_m` `:2768`) can be unit-tested on CPU if the module imports without triton/gluon; otherwise copy them.

## 5. Sources and checks not completed
- M3.1 dims: WebSearch snippet of `https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/main/config.json` (not fetched directly; direct fetch denied). Verify `hidden_size`, `num_local_experts`, `num_experts_per_tok`, `intermediate_size`, `shared_intermediate_size` against the real file before using the roofline.
- Not checked: default cuda-graph capture sizes (no default list found in `server_args.py`); the contents of padded rows; whether `is_hopper_plus` is false on gfx950 (affects the FP32 router GEMM path at `minimax_m3.py:188-190`).
- No file under `/c/work/ts2` was modified. Report written to `/c/work/notes/moe.md`.
