> **Working notes.** Layer count and vocabulary are from search excerpts, as stated. The `eh_proj` item is implemented on this branch (README change 2).

# GLM-5.3 decode on MI355X (gfx950) under TokenSpeed: model dims, decode trace, comm inventory, ranking

Scope: read-only static analysis of `/c/work/ts2` (HEAD 61462b2b) plus `gh` reads of upstream PRs and CI. No GPU runs. Nothing committed or pushed. Confidence labels: [code] = read in source, [PR] = stated in a merged/open PR body, [web] = Hugging Face data not in the repo, [est] = my estimate, [unverified] = not checked.

## 0. Bottom line

- Two GLM-5.3 variants exist. Base `GLM-5.3` uses the DeepSeek-V3.2-style DSA path in `glm5.py` (MLA + DSA indexer, 256 routed experts). `GLM-5.3-Flash` is a KDA+DSA hybrid in `glm53_flash.py` (288 experts, mHC). The AMD recipes are `amd/GLM-5.3-Quark-MXFP4-AttnFP8` (base) and `amd/GLM-5.3-Flash-Quark-MXFP4` (Flash).
- Per decode step the target emits about 2 collectives per layer, all all-reduces (no per-layer all-gather or reduce-scatter in the default AMD layout). Both are fused with the adjacent RMSNorm (Iris, gfx950). With MTP-3 the step is roughly 156 target all-reduces, plus about 9 draft-side collectives, plus about 4 logits/argmax collectives, so roughly 169 per step [code].
- On AMD the MoE combine is deferred into the next layer's fused all-reduce+norm (`COMBINE_IN_ALLREDUCE` engages on gfx950 for GLM at TP4 and TP8) [code, PR 4229, PR 4086]. The shared expert runs inside the routed A4W4 launch (`SHARED_EXPERT_IN_ROUTED`) [code, PR 4086/4609].
- No measured communication share exists for GLM on AMD anywhere I could find (repo, PR bodies, CI). Any share number is my estimate. With a per-AR latency of 5 to 15 us the budget is 0.85 to 2.5 ms per step. The step time is not measured in the repo, so the share is unknown.
- Biggest measurable lever I could identify is TP4 vs TP8 for decode with the all-reduce included. The repo has no TP8 MoE decode numbers, only TP4 numbers (PR 4229). Next after that: the drafter's standalone `eh_proj` all-reduce (3 per step), and the Triton sampler's vocab-shard candidate gather (1 per step).

## 1. Model dimensions

### 1a. GLM-5.3 base (`glm5.py`, `glm_moe_dsa_nextn.py`)

| Item | Value | Source |
|---|---|---|
| Architecture | `GlmMoeDsaForCausalLM`, reuses `DeepseekV3DecoderLayer`, `CommManager`, `MoEBlock` | [code] `configs/model_config.py:85-103`, `models/glm5.py:2749`, `models/glm5.py:3019` |
| Hidden size | 6144 | [code] `tokenspeed-kernel/benchmarks/amd/gfx950/glm53/README.md`, [web] HF `zai-org/GLM-5.3` config |
| Layers | 78 | [web] HF config (search excerpt). Not in repo. [unverified] |
| Dense layers | first 3 (`first_k_dense_replace=3`), rest MoE | [web] HF. Repo default for the Flash config is also 3 (`glm53_flash_config.py`) |
| Routed experts / top-k | 256 / 8 | [code] README and `moe.json`; [web] HF |
| Shared experts | 1, MoE intermediate 2048 per expert | [code] README; `deepseek_v3.py:~440` builds shared expert with `moe_intermediate_size * n_shared_experts` |
| Per-rank MoE intermediate | 512 at TP4, 256 at TP8 | [code] README |
| Routing | sigmoid + `noaux_tc` correction bias, normalized top-k, `routed_scaling_factor` | [code] `deepseek_v3.py:373-450`, `338-372` |
| Attention | MLA (absorbed decode) + DSA sparse top-k | [code] `glm5.py:2749`, `deepseek_v3.py:541` |
| Heads | 64 query heads (16/rank at TP4, 8/rank at TP8) | [code] README |
| q LoRA / kv LoRA | 2048 / 512 | [code] README |
| qk nope / rope / v | 192 / 64 / 256 | [code] README |
| DSA indexer | 32 heads x 128 dim, top-2048, 64-token pages, fp8_scaled Index-K | [code] README; `glm5.py:365` (`GlmDsaIndexer`), `ReplicatedLinear` at `glm5.py:395/402/409` |
| Vocab | 154880 (Flash config default; base value [unverified]) | [code] `glm53_flash_config.py:94` |
| NextN / MTP | 1 NextN layer inside the base checkpoint; recipe uses `--speculative-num-steps 3`, eagle topk 1, draft tokens 4 | [code] `recipes.ts` 300-325, `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml` |
| Quantization (AMD) | Quark MXFP4 for routed and shared experts (A4W4 dynamic MXFP4), block-FP8 128x128 for attention projections, FP8 KV cache, fp8_scaled Index-K | [code] `docs/recipes/glm-5-3.md`, README |

### 1b. GLM-5.3-Flash (`glm53_flash.py`, `glm53_flash_config.py`)

- 45 layers, hidden 4096, 64 heads, 288 routed experts, top-8, 1 shared, MoE intermediate 2048, first 3 dense, vocab 154880 [code, `glm53_flash_config.py:94-160`].
- Layer types: every 4th layer (`layer_id % 4 == 3`) is DSA, the rest are KDA (linear attention) [code, `glm53_flash_config.py:~195-205`]. That is 11 DSA and 34 KDA layers.
- mHC with `hc_mult=4` (four residual streams, Sinkhorn 20 iterations) [code]. This changes the residual/all-reduce shape. I did not measure the message size it produces. [unverified]
- AMD recipe: TP4, `--ep-size 1`, `--sampling-backend triton`, MTP-3 [code, `recipes.ts`, `docs/recipes/glm-5-3-flash.md`].

## 2. Serve flags

### 2a. Base GLM-5.3, AMD (`docs/.vitepress/theme/recipes.ts` ~296-325)

```
ts serve --model amd/GLM-5.3-Quark-MXFP4-AttnFP8 --trust-remote-code
  --quantization mxfp4 --tensor-parallel-size 8 --ep-size 1
  --kv-cache-dtype fp8 --max-model-len 262144 --max-num-seqs 128
  --sampling-backend triton --draft-model-path-use-base
  --speculative-algorithm MTP --speculative-num-steps 3
```

- Attention backend, MoE backend, and comm backend are not set by the recipe. They resolve automatically on gfx950 [code].
- Recipe and CI differ. `test/ci/eval/glm-5.3-mxfp4-mtp-evalscope-gsm8k-amd.yaml` uses `--attn-tp-size 4 --ep-size 1 --max-num-seqs 32 --sampling-backend greedy --speculative-num-draft-tokens 4`. CI is greedy; the recipe is triton.
- Sampler note from the recipe: `--sampling-backend triton` must stay set on AMD or temperature/top_p/top_k are ignored [code, `docs/recipes/glm-5-3.md`].

### 2b. Flash, AMD (`test/ci/eval/glm-5.3-flash-mxfp4-mtp-evalscope-aime26-amd.yaml`)

`--attn-tp-size 4 --ep-size 1 --quantization mxfp4 --sampling-backend triton --speculative-algorithm MTP --speculative-num-steps 3 --speculative-num-draft-tokens 4 --max-num-seqs 16`.

### 2c. Automatic resolution that matters for comm [code]

- `server_args.py` `resolve_communication` (~2745-2765): allreduce fusion auto-enables on AMD for single-node TP with no attention DP. Attention DP disables it.
- `server_args.py:1013` `layer_boundary_norm="fused"`, `:1024` `moe_combine_order="rank"`, `:1109` `comm_fusion_max_num_tokens=2048`.
- `mapping`: with `--ep-size 1`, `moe_tp_size = stage_world // ep = attn_tp`, and `dense_tp = attn_tp` [code, `server_args.py:1838-1860`]. So all three groups are equal, which selects the all-reduce layout (`comm_manager.py:458`).
- `--tensor-parallel-size` is an alias for `--attn-tp-size` [code, `server_args.py:6501-6520`].

## 3. One decode layer, kernel by kernel (base GLM-5.3, AMD gfx950, TP4 or TP8, EP1)

Comm row numbers refer to `CommManager` in `distributed/comm_manager.py`. The all-reduce route is picked in `distributed/comm_backend/auto.py` (`AutoBackend.all_reduce` ~469, `_all_reduce_one` ~509). Iris kernels are in `tokenspeed-kernel/python/tokenspeed_kernel/ops/communication/`.

| # | Step | Kernel / launch | File:line | Comm |
|---|---|---|---|---|
| 1 | Input norm for this layer, consuming the previous layer's deferred MoE combine plus residual | Fused `moe_combine_allreduce_residual_rmsnorm` (Iris) when the producer deferred; else `allreduce_residual_rmsnorm` | `comm_manager.py:879` (`input_reduce_norm`), `:909` (group-fp8 variant), `ops/communication/__init__.py:318` and `:396`, `iris.py:1409` and `:1433` | **AR #2 of previous layer (fused)** |
| 2 | Fused q_a/kv_a projection (block-FP8 GEMM, decode) | `gluon_mm_fp8_blockscale_decode_gfx950` | `glm5.py:2908`; kernel `ops/gfx950/gemm/mxfp8/blockscale_decode.py:192` | none |
| 3 | `pre_attn_comm` | identity under AR layout (`needs_pre_attn_all_gather` false) | `comm_manager.py:463-482`, `glm5.py:2921` | none (no all-gather) |
| 4 | q/kv RMSNorm | `FusedRMSNorm` | `glm5.py:2936` | none |
| 5 | q_b_proj (block-FP8) | `apply_on_rows` GEMM | `glm5.py:~2950` | none |
| 6 | Indexer: wq_b, wk, weights_proj (replicated), index-K write with rotation | `GlmDsaIndexer.forward_unrotated` | `glm5.py:365-515`, `:395/402/409` | none (ReplicatedLinear) |
| 7 | Decode top-k over the Index-K cache, BF16 queries, fp8_scaled pages | `gluon_dsa_decode_topk_standard_gfx950` (standard cache, fp8_scaled); `gluon_dsa_decode_topk_fp8_rows_gfx950` and `_fp8_gfx950` are the alternatives | `glm5.py:876` (`_compute_decode_topk_indices`); `ops/gfx950/attention/dsa/standard_cache_logits.py:1208`, `indexing.py:46` | none (owned top-k only with KVP, `glm5.py:2829`) |
| 8 | MLA prologue: query absorption + RoPE + KV write | `mla_absorb_rope_set_kv_buffer` (BF16 decode up to 1024 rows, per PR 4094); otherwise separate `forward_absorb_qkv_proj` | `deepseek_v3.py:1397`; PR 4094 | none |
| 9 | Sparse decode core over FP8 cache, 64-key tiles from 32 rows | `_dsa_sparse_decode_fp8_kernel` | `ops/gfx950/attention/dsa/attention.py:1560` | none |
| 10 | Merged split-reduce + absorbed value projection (w_vc), FP8 out for o_proj | `_dsa_dense_mfma_reduce_project_kernel` via `_launch_dense_mfma_reduce_project` | `attention.py:2152`, `:3949`; `glm5.py:~2755` (`owned_decode_value_weight`) | none |
| 11 | o_proj (block-FP8 in, FP8 codes from producer) | `RowParallelLinear(reduce_results=False)` | `deepseek_v3.py:808-840` (`reduce_results=reduce_attn_results and not has_head_tp`), `glm5.py:~2980-2990` | **none inside o_proj**; the reduce is in step 12 |
| 12 | Post-attention reduce + residual + post-attn RMSNorm | `forward_with_allreduce_fusion` → Iris `allreduce_residual_rmsnorm` | `comm_manager.py:962`; `layernorm.py:180`; `iris.py:1433` | **AR #1 (fused with norm)** |
| 13 | Router: gate GEMM + biased sigmoid top-k (fused on AMD) | `gluon_sigmoid_bias_topk_gfx950` | `block.py:122` (`fused_router_topk_output`), `:198` (`route`); `ops/gfx950/moe/mxfp4/routing.py:663`; gate GEMM `deepseek_v3.py:359-372` (AMD uses `mm`) | none |
| 14 | Routed A4W4 experts (decode stream of 16-route blocks) with shared expert fused in the same launch | `gluon_mxfp4_a4w4_moe_apply_gfx950` (registration `tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/gluon.py:3154`, traits ~3168-3172; launch `ops/gfx950/moe/mxfp4/mxfp4_gemm.py:3203`) | `block.py:275` (`forward`), `moe/expert.py` | none inside the kernel. Its down-projection K-split partial is reduced by the AR in step 15 |
| 15 | MoE combine is deferred: routes are not finalized here | `block.py:237` `forward_deferred_combine`; enabled by `defers_combine` `block.py:221` and `comm_manager.py`-side `should_fuse` | `deepseek_v3.py:2015` (`defers_moe_combine`), `:450` (fusions list incl. `COMBINE_IN_ALLREDUCE`) | nothing here; the AR is #2 in the next layer's step 1 |
| 16 | Finalize + reduce + residual + next input norm | Fused `moe_combine_allreduce_residual_rmsnorm` (row-owned Iris kernel on gfx950) | `ops/communication/__init__.py:318`, `iris.py:1409` | **AR #2 (fused with finalize and next norm)** |
| - | Fallback when not deferred (e.g. some prefill cases) | `gluon_moe_finalize_add_shared_gfx950` | `ops/gfx950/moe/finalize.py:72` | AR (plain, `post_moe_comm` `comm_manager.py:695`) |

Notes:
- Step 1 and step 16 are one collective each. There is no separate MoE all-reduce when the deferred path runs. The layer therefore has 2 all-reduces, both fused with an RMSNorm.
- The shared expert lives inside step 14 when `SHARED_EXPERT_IN_ROUTED` is active. `block.py:110-116` drops the separate shared expert after load (`shared_experts=None`). The fused launch also deferred the combine (`defers_combine` requires `shared_experts is None`, `block.py:221-236`).
- On HIP the shared-expert alt-stream overlap is disabled. `block.py` says the fork overlaps only under CUDA-graph capture on the stream fork, and `expert.py:888-894` gives `supports_deferred_cuda_finalize = is_nvidia and ...`. So on AMD there is no compute/comm overlap inside the MoE block.
- Decode has no per-layer all-gather in this layout. The only all-gathers in `glm5.py` are `_gather_prefill_topk_rows` (`glm5.py:1438`, called from the prefill path at `glm5.py:1390`), which are prefill-only.
- Decode has no DCP/KVP exchanges in the GLM AMD recipe, so the RCCL-heavy path of PR 4614 (about 185 small kernels per step) does not run here.

## 4. Communication inventory per decode step

Message size per collective: hidden 6144 BF16 = 12,288 bytes per row. Rows = 4 x requests (3 drafts + current token per request, verify shape, per `glm53/README.md`).

| Concurrency (requests) | Rows | Per-collective payload |
|---|---|---|
| C1 | 4 | 48 KiB |
| C4 | 16 | 192 KiB |
| C8 | 32 | 384 KiB |
| C16 | 64 | 768 KiB |
| C32 | 128 | 1.5 MiB [est, extrapolated] |
| C64 | 256 | 3 MiB [est, extrapolated] |

Which kernel serves each collective [code]:
- Iris one-shot/two-shot all-reduce with fused RMSNorm: the window is 16 MiB for TP4 and TP8 on CDNA4 (`ops/communication/iris.py:64`, `_CDNA4_ALL_REDUCE_MAX_BYTES`). Every decode payload above fits in the window, so the Iris path is selected (`auto.py` tiered order: trtllm, then Iris if the group maps, then NCCL). The trtllm one-shot cap is `MAX_ONESHOT_BYTES = 2 MiB` (`comm_backend/trtllm_allreduce.py:41`), but trtllm is not armed on this AMD path, so it does not apply.
- Fused path cap `comm_fusion_max_num_tokens=2048` rows: far above decode (C64 = 256 rows).
- Logits and drafter argmax: see section 4c.

### 4a. Per-step count (MTP-3, base GLM-5.3, TP4 or TP8, EP1)

| Source | Count per step | Kind | Notes |
|---|---|---|---|
| Target layers: AR after attention (fused with post-attn norm) | 78 | AR (Iris, fused) | `comm_manager.py:962` |
| Target layers: AR after MoE (fused with next input norm / final norm) | 78 | AR (Iris, fused, with finalize) | `comm_manager.py:879`, `:988`, `iris.py:1409` |
| Embedding | 0 or 1 | [unverified] | not traced |
| Target logits | 1 | candidate gather (Triton vocab-shard) or word-max | see 4c |
| Draft NextN, per draft step (x3) | 1 `eh_proj` AR + 2 layer ARs = 3 | 1 plain AR (not fused) + 2 fused | `deepseek_nextn.py:131-137` (`RowParallelLinear(reduce_results=True)`) |
| Draft argmax, per draft step (x3) | 1 | word-max all-reduce | `logits_processor.py` `VocabParallelArgmax` (~line 210); AMD falls back here because `_prepare_dist_argmax` requires `is_nvidia` (`logits_processor.py:825`) |
| **Total** | **about 169 per step** (156 target layer + 1 logits + 9 draft layer/eh + 3 argmax) | | Without MTP: about 157 |

Under the all-reduce layout, all collectives in the target are all-reduces. There are no reduce-scatter or all-gather collectives per layer, so the RSAG path (`comm_manager.py:474-483`, `post_attn_comm` RS branch at `:565-578`) is not used for GLM on AMD.

### 4b. Time budget (estimate, low confidence)

No per-collective latency for GLM payloads on MI355X exists in the repo. The Iris README and `iris.py:57-64` say Iris TP4/TP8 beats RCCL by 10-35% up to 4 MiB and 3-12% from 16 MiB, but give no absolute microseconds for 48 KiB to 768 KiB. So:

| Assumed per-AR latency | 169 collectives per step |
|---|---|
| 5 us | about 0.85 ms |
| 10 us | about 1.7 ms |
| 15 us | about 2.5 ms |

I do not have a measured decode step time for GLM on AMD. PR 4094 gives one anchor: merging projections and folding absorption save about 0.7 ms per MTP verify forward at TP8. The comm share is therefore unknown and I would not quote a percentage.

### 4c. Logits and argmax

- `--sampling-backend triton` (the recipe setting) is `TritonSamplingBackend`. Its base `reads_only_argmax()` returns False (`sampling/backends/base.py:571`; only `greedy.py:306` returns True). So `fuse_argmax()` is not called (`execution/model_executor.py:872-880`).
- Triton sets `_vocab_shard_top_k = 128` when tp>1, no logprobs (`sampling/backends/triton.py:250-265`). `keep_sampled_logits_vocab_sharded` then leaves logits sharded, and the sampler gathers candidates per shard (`logits_processor.py:552-570`, `triton.py:296`).
- Estimated candidate payload: 128 candidates x (fp32 value + int32 index) x TP ranks per row. At TP8 that is about 8 KiB per row, or about 512 KiB at 64 rows (C16) [est].
- Drafter (`do_argmax=True`): word-max all-reduce of 8 bytes per row (`logits_processor.py` `VocabParallelArgmax`), negligible bytes but one launch.

## 5. Evidence from the repo, CI, and PRs

### 5a. CI and gh

- `gh run list` on `lightseekorg/tokenspeed` (last 200) and `ajith-sirra-amd/tokenspeed` (last 200): no run has GLM in its title or workflow. The fork's last 200 are all MiniMax bring-up runs. The upstream AMD runs (MI350, MI450, Kernel Benchmark) are for other PRs. So no GLM CI performance numbers are recorded in those runs.
- CI configs that do run GLM on AMD: GSM8K for base (threshold 0.94, greedy, TP4), AIME26 for Flash (threshold 0.83, MTP-3, TP4). These are accuracy gates, not performance.

### 5b. Measured numbers in PR bodies (merged unless noted)

| PR | Claim (quoted or summarized) | Relevance to comm |
|---|---|---|
| #4614 (merged) | KVP decode on gfx950 went through RCCL: about 185 small kernels per GLM-5.3 KVP4 step. Iris pull exchange cut it. TP4 KVP4 decode steps 11-15% faster at 150K and 300K context. GSM8K 97.42%. | Only for KVP. Not in the default recipe. |
| #4229 (merged) | GLM-5.3 TP4 MoE block per layer, graph replay, cold weights. Decode: 1 token 53.3 -> 25.8 us, 16 tokens 122.7 -> 71.2 us, 64 tokens 166.5 -> 116.7 us, 160 tokens 198.1 -> 156.7 us. Prefill 8192 tokens 1237 -> 1029 us. | MoE block time, does not state whether the AR is included. Shows TP4 path with deferred combine. |
| #4094 (merged) | Merged w_vc projection and absorbed query fold save about 0.7 ms per MTP verify forward at TP8. | Kernel fusion reduces launches, the same class of gain as comm fusion. |
| #4086 (merged) | A4W4 decode stage 1 streams wide experts in 16-route blocks, 1.5-1.8x faster than register-resident. Fused shared expert in the launch. | MoE kernel, no comm. |
| #4609 (merged) | Fused shared-expert weights held once: 4.78 MiB saved per MoE layer per rank at TP4, 2.39 MiB at TP8 (base GLM). | Memory, not comm. |
| #4241 (merged) | Producer-quantized FP8 rows from the fused AR+norm, for qkv_a and o_proj. Removes a quantize launch. | Confirms the AR+norm fusion is on the decode path. |
| #4245 / #4094 / #4588 | Indexer decode, router+top-k fused for Flash. | Kernel only. |
| #4123, #4394, #4154 | AMD kernel benchmarks and checkpoint CI gates. | Setup for the above. |

No PR body gives a per-collective latency, a comm share, or a TP8 MoE decode number.

### 5c. AMD ops README (`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md`)

- Lines ~4211-4230: GLM-5.3 at TP4 takes the non-deferred A4W4 kernel because the deferred EP kernel is about 3.1% relative RMS error vs 0.17%; the deferred path is EP-only and changes outputs.
- Lines ~4292-4320: gfx950 slot-sum finalize; GLM prefill MoE output (8192 tokens: 805 MB of routes, 100 MB shared rows, 100 MB out).
- No comm latency table in the README. The `_iris/README.md` has none either.

## 6. MiniMax-M3.1 comparison (`python/tokenspeed/runtime/models/minimax_m3.py`)

Dims [web, not repo-verified]: 60 layers (HF), hidden 6144, 64 query heads / 4 KV heads, 128 experts top-4, 1 shared expert, dense intermediate 12288, MoE/shared intermediate 3072 (HF search snippet, conflicting excerpts). Treat as [unverified] until read from the checkpoint config. Source: [HF MiniMax-M3 config](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json), [HF M3.1-Flash config](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json).

Structure [code]:
- `MiniMaxM3DecoderLayer` (`minimax_m3.py:574`) uses the shared `BaseDecoderLayer.forward`, so the same `CommManager` path runs (`models/base/decoder_layer.py:138-240`).
- o_proj is `RowParallelLinear(reduce_results=False)` (`minimax_m3.py:508-516`). The reduce is in `post_attn_reduce_norm`, so the attention all-reduce is also fused with the norm.
- Dense MLP `reduce_results=False` (`minimax_m3.py:~630-640`), reduced by `post_dense_comm`.
- MoE block `MiniMaxM3SparseMoeBlock` (`minimax_m3.py:97`) with `fusions=(FINALIZE_ADD_SHARED,)` only (~line 190). It does **not** set `ROUTER_TOPK`, `SHARED_EXPERT_IN_ROUTED`, or `COMBINE_IN_ALLREDUCE`. The shared expert is a separate `GatedMLP.tensor_parallel` reduced once over the MoE group (`minimax_m3.py:170-179`).
- The `MiniMaxM3` router is `ReplicatedLinear` in fp32 (`minimax_m3.py:~180`) with `dsv3_router_gemm` only on Hopper-plus, so the AMD router is a plain fp32 GEMM plus a separate top-k.

Per-layer comm difference on AMD:
- Both models: 2 all-reduces per layer, fused with norms at the attention and MoE boundaries (`should_fuse` depends on `use_all_reduce_norm_fusion`, not on MoE fusions).
- GLM: finalize and shared-expert add are inside the deferred path; combine is absorbed into the all-reduce (`COMBINE_IN_ALLREDUCE`).
- MiniMax: `FINALIZE_ADD_SHARED` cannot defer on AMD (`expert.py:888-894` returns False off NVIDIA), so the routed finalize, the shared-expert GEMM, and the add are separate launches before the fused all-reduce. That is about one extra launch per MoE layer plus the shared-expert GEMM kernel [est: 3-6 us per layer, so 0.2-0.4 ms per step over 60 layers, low confidence].
- MiniMax has no MTP in the AMD recipe (DSpark draft instead). Per-step draft comm would differ. [unverified]

## 7. Ranked communication opportunities

Estimates are per decode step unless noted. [est] = my estimate. Confidence: H/M/L.

| Rank | Opportunity | Where | Estimated gain | Also applies to MiniMax-M3.1? | Confidence |
|---|---|---|---|---|---|
| 1 | **Measure per-AR latency for 48 KiB to 768 KiB on TP4 vs TP8, MI355X, with fused norm.** Decide the TP width from measured totals, not from the MoE block alone. TP8 doubles the all-reduce ring width (4 to 8 ranks) for the same 156 collectives, while halving per-rank MoE and attention work. | `comm_backend/auto.py:469-560`, `iris.py:57-64` | Unknown until measured. If AR is ~10 us, TP8 costs ~1.6 ms more collective time than TP4 at the same message size [est, needs measurement]. | Yes, for MiniMax with the same layout. | M (direction), L (magnitude) |
| 2 | **Fold the MTP drafter's `eh_proj` all-reduce into the decoder's input norm.** Today it is a standalone plain RowParallel AR, and `input_reduce_norm` with `residual=None` does not fuse (`comm_manager.py:879-906`). | `deepseek_nextn.py:131-137` (`reduce_results=True`), `glm_moe_dsa_nextn.py` `forward`, `comm_manager.py:879` | 3 launches and 3 AR latencies per step: about 15-45 us, 1-3% of a step [est] | Only if MiniMax runs MTP (it does not in the AMD recipe) | M |
| 3 | **Keep logits sharded but gather fewer candidates, or move the candidate gather into the fused all-reduce.** The Triton sampler's shard gather is one collective per target step with about 0.5 MB at C16. | `sampling/backends/triton.py:250-265`, `logits_processor.py:552-570` | About 10 us per step [est] | Yes; MiniMax uses the same recipe flags | L |
| 4 | **Overlap the post-attention AR with router/shared-expert compute on AMD.** The alt-stream fork is CUDA-graph-only and disabled on HIP (`block.py` StreamFork, `expert.py:888-894`). With `SHARED_EXPERT_IN_ROUTED` there is no shared-expert compute left to overlap for GLM. | `layers/moe/block.py` forward, `StreamFork` | Up to one AR per layer (about 0.8 ms ideal over 78 layers), realistic 20-30% [est] | Yes for MiniMax, where the shared-expert GEMM is still separate (more to overlap). | L |
| 5 | **Fuse MiniMax's finalize + shared add into the fused all-reduce, as GLM does.** Needs a deferred-finalize kernel that declares `supports_deferred_finalize` for AMD, and `deferred` gated to NVIDIA only today. | `expert.py:888-894`, `minimax_m3.py:~190` | About 0.2-0.4 ms per step over 60 layers [est] | MiniMax only | L |
| 6 | **KVP decode exchange moves onto Iris pull** (already merged for KVP4 in PR #4614). Not on the default recipe. | `glm5.py:2829`, PR #4614 | 11-15% of step at 150K+ context per PR, but only with `--decode-context-parallel-size` / KVP | Kimi-K3.1 already uses it; MiniMax not wired | M (for KVP users) |
| 7 | **Do not enable attention DP for GLM decode on AMD.** Attention DP switches off allreduce fusion (`server_args.py` ~2745-2765), turning every fused AR+norm back into AR plus a separate norm. | `server_args.py` `resolve_communication` | Avoid a loss of 156 fused boundaries | Same for MiniMax | H |
| 8 | **EP instead of TP for experts (EP8 on AMD).** Not usable on gfx950 A4W4 today: the deferred EP kernel is less accurate (PR #4229) and the TP-EP path is refused without `supports_mixed_tp_ep`. NVIDIA recipe uses EP8 with `flashinfer_trtllm`. | `expert.py:~650-660`, `ops/gfx950/moe/mxfp4/` | Would replace the MoE AR with all-to-all dispatch/combine; unknown, not evaluated | Same | L |

Things I checked that are not opportunities:
- No per-layer all-gather or reduce-scatter in decode (section 3 notes). The prefill-only top-k all-gather (`glm5.py:1438`) does not run at decode.
- `--moe-combine-order slot` vetoes fusion (`server_args.py:2916-2931`). Do not use.
- Quantized all-reduce (`--allreduce-quantization`) only applies above 2048 rows, which decode never reaches.

## 8. Open items (not verified; checkable next)

1. Confirm the base GLM-5.3 config values from the repo or the checkpoint (`num_hidden_layers`, dense intermediate, `vocab_size`, `n_group`/`topk_group`). Right now the layer count 78 and vocab 154880 are from HF search excerpts only.
2. Confirm the MiniMax-M3 config from the checkpoint (60 layers, 128 experts, shared intermediate). The HF snippets conflict.
3. Measure the decode step with a trace (`TOKENSPEED` profiler or rocprof) to get the actual share of collectives. Without this, section 4b is an estimate.
4. Check the Flash KDA layers' comm (the mHC all-reduce shape) in `glm53_flash.py:1408-1670`. I did not trace the KDA branch.
5. Check whether the Triton sampler shard path is actually taken on AMD (requires `supports_vocab_shard` for the triton backend, `triton.py:296-305`, and `keep_sampled_logits_vocab_sharded` at `model_executor.py:876-884`). I read the gate, not the runtime decision.

## Sources

- Repo: `/c/work/ts2` at HEAD 61462b2b (files cited inline).
- Upstream PRs (gh): [#4614](https://github.com/lightseekorg/tokenspeed/pull/4614), [#4229](https://github.com/lightseekorg/tokenspeed/pull/4229), [#4609](https://github.com/lightseekorg/tokenspeed/pull/4609), [#4241](https://github.com/lightseekorg/tokenspeed/pull/4241), [#4086](https://github.com/lightseekorg/tokenspeed/pull/4086), [#4094](https://github.com/lightseekorg/tokenspeed/pull/4094).
- Hugging Face (web, unverified against checkpoint): [GLM-5.3 config](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json), [GLM-5.3-Flash config](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json), [MiniMax-M3 config](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/main/config.json), [MiniMax-M3.1-Flash config](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/main/config.json).
