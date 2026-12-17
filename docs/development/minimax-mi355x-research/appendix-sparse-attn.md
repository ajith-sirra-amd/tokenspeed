> **Working notes.** Byte counts assume one or two local KV heads because the repository does not pin them. Finding F1 is implemented on this branch (change A in [kernel findings](03-kernel-findings.md)) with a different design from the one sketched here: a one-wave kernel that walks visible blocks only, which also removes the 8x over-scan caused by the page-table-wide score buffer. The reasoning that the row kernel is latency-bound was inferred here and then supported by offline compilation (39 barriers at 8 waves).

# MSA decode kernel analysis (MiniMax M3.1, gfx950, TP4, 128K ctx, spec=8)

Static analysis only (no GPU, no torch). Measured us are from the user's profile run 49545807663. Byte and bandwidth figures assume per-rank index/KV heads Hkv_local = 1 or 2; the repo does not pin M3.1's per-rank head counts. Items marked (inferred) are source-level reasoning that needs rocprof confirmation.

## 1. Kernel map

| Measured name | Source | Grid | What it does |
|---|---|---|---|
| gluon_msa_nvfp4_decode_scores_gfx950 | `tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/attention/msa/indexer.py:83-263`; registered in `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/gluon.py:35-88` | (requests, 256 chunks) | Scores every visible 128-token NVFP4 index block per request against all spec-row x index-head queries via MFMA. Writes FP32 block scores with forced init/local blocks at +inf. |
| _dsa_logits_topk_kernel | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/dsa/_triton/topk.py:1358-1405`, launched from `_topk_with_padding` (1732-1790) | (rows,) with rows = tokens x index_heads | Per-row top-16 over 1024 FP32 scores. Called with `seq_lens=None` (`msa/_triton/indexer.py:659-664`), so every row scans all 1024 columns. |
| _sparse_decode_kernel | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/msa/triton.py:189-343`, launch 527-573 | (tokens x chunks, Hkv) | Exact attention over the 16 selected blocks per token. Splits the 16 blocks across `chunks` partials that each return an LSE. |
| _merge_decode_kernel | `msa/triton.py:348-395`, launch 574-593 | (tokens, Hq) | LSE-weighted merge of the chunk partials. |
| _store_index_k_kernel | `msa/_triton/indexer.py:79-117`, launch 475-489 | (tokens,) | Writes one index key per token into the index cache, every decode step, every sparse layer. |
| _gqa_prologue_kernel (x2) | `tokenspeed-kernel/python/tokenspeed_kernel/ops/attention/prologue/triton.py:354` (launch 1079-1107 inside `triton_gqa_prologue` at 981) | (ceil(T/BLOCK_T), Hq+Hkv) | Launch 1: qk_norm_rope on index_q/index_k (`prologue/__init__.py:229-263`, no cache write). Launch 2: main q/k/v prologue plus K/V cache write (`python/tokenspeed/runtime/layers/paged_attention.py:350-368`). |

Call chain: `models/minimax_m3.py:473-475` (is_sparse) -> `MiniMaxM3Indexer.forward` (431-449) -> `MiniMaxM3Attention.forward` (542-570) -> `PagedAttention.forward` (`paged_attention.py:263-286`, prologue then attend) -> `backends/paged/msa.py:301-320` (decode) -> `ops/attention/msa/__init__.py:273-413` -> `triton_minimax_msa_decode_with_kvcache` (`msa/triton.py:715-773`) -> `minimax_indexer` (`msa/_triton/indexer.py:369-665`) then `minimax_sparse_attention` (`msa/triton.py:428-644`).

On gfx950 with the NVFP4 index cache, the indexer takes the Gluon scorer (`indexer.py:521-534`, `chunks=256` fixed in `gluon.py:87`), then `_topk_with_padding` (`indexer.py:659`), then `_sparse_decode_kernel` and `_merge_decode_kernel` with `target_grid = 256` (`msa/triton.py:509`).

## 2. Measured baseline per layer (us)

| | C4 | C8 | C16 |
|---|---|---|---|
| scorer | 25.4 | 38.7 | 64.0 |
| topk | 19.5 | 19.5 | 19.5 |
| sparse | 10.9 | 17.0 | 28.7 |
| merge | 4.1 | 4.1 | 4.1 |
| store_index_k | 4.5 | 4.5 | 4.5 |
| gqa_prologue x2 | 8.8 | 8.8 | 8.8 |
| MSA sum | 73.2 | 92.6 | 129.6 |

x60 layers: MSA kernels are about 4.4 / 5.6 / 7.8 ms per step. Layer totals of ~300 / ~420 us include GEMMs and MoE, which are out of scope.

## 3. Findings, ranked by expected end-to-end gain

### F1. topk: 19.5 us is a per-program latency floor (inferred), not work

Work is tiny. Rows are tokens x index_heads (1 per rank when Hkv_local = 1), so 32 / 64 / 128 rows of 1024 FP32 values at C4 / C8 / C16. That is 128 KB to 512 KB total, well under 1 us of HBM time.

Why it is flat across concurrency:
- `seq_lens=None` (`indexer.py:659`, topk.py:1925/2035) means `row_cols = 1024` and no early exit.
- One program per row, and the row count is far below the 256-CU capacity, so wall time is one program's serial critical path, independent of rows.
- With `block_n = min(n_cols_padded, 2048) = 1024` (topk.py:1764) there is a single tile. The body is `tl.bitonic_merge` + `tl.topk` + `tl.sort` over packed 64-bit keys (topk.py:1392-1400) with `num_warps=8` (topk.py:1786). Eight warps for 1024 elements is oversubscribed, and the sort network carries cross-warp barriers.
- The radix path is not taken, since `_RADIX_TOPK_MIN_COLS = 32768` (topk.py:40).

Expected gains:
- **Quick win, same numerics:** change `num_warps=8` to 1 or 2 at topk.py:1786, and benchmark. Hypothesis: 19.5 -> 5-8 us. Save 11-15 us per layer, at every C. x60 = 0.7-0.9 ms per step.
- **Restructure (larger gain):** a new kernel where each program owns one (request, query-row): load 1024 values across the lanes, then select top-16 by 16 rounds of warp-wide max-reduce, masking the winner each round. Tie-break must match the current packing (`index_keys = n_cols_padded - offsets` at topk.py:1388, so the lower index wins ties). Estimated 2-3 us for the whole top-k. Save about 16-17 us per layer x60 = ~1.0 ms per step.
- Also fold the 8-row query batch into one program per request so the row count drops to requests.

Exactness: the selected set is identical if the tie-break matches. Ordering of output indices does not matter to the sparse kernel, which iterates `selected_blocks` as a set (`msa/triton.py:273`). Invalid slots must still be -1 (topk.py:1401-1404).

Validation (CPU): compare the selected set against `torch.topk` on random FP32 with forced +inf (`indexer.py` forced logic), including ties. GPU: compare to `_topk_with_padding` for rows in {32, 64, 128, 256}, cols=1024, and time num_warps in {1, 2, 4, 8} with rocprof.

### F2. _sparse_decode_kernel: about 35% of HBM peak, serialized per block

Bytes per layer. Each token reads its own 16 selected blocks. Per (token, kv-head): 16 x 128 tok x 128 dim x 1 B (FP8) x 2 (K and V) = 512 KB. Totals:
- Hkv_local = 1: C4 16 MiB (2.1 us at 8 TB/s); C8 32 MiB (4.2 us); C16 64 MiB (8.4 us).
- Hkv_local = 2: double those (C16 = 128 MiB, 16.8 us).
- BF16 cache doubles again.

Measured marginal rate: C4->C8 +6.1 us for +16 MiB (2.75 TB/s at Hkv=1); C8->C16 +11.7 us for +32 MiB (2.9 TB/s). Against 8 TB/s peak, the kernel runs at roughly 35% of roofline on the marginal bytes. Linear fit ~5 us intercept + ~1.5 us per serially processed block per CTA. Blocks per CTA = 16 / chunks = 2 / 4 / 8 at C4 / C8 / C16 (Hkv=1), so the inner loop length drives the time.

Causes (inferred):
- The inner loop is serial: `for selected_offset in tl.range(...)` (`msa/triton.py:273`). Each iteration has a dependent page-table load (line 277, page = block_table[block]), then K load, dot, softmax, V load, dot. `num_stages=2` (line 571) does not pipeline the page lookup.
- Each token re-reads K/V for its 16 blocks. The 8 spec rows of a request share most blocks (prefix sharing), but each (token, chunk) program loads them independently, so L2 reuse is accidental.
- MFMA tile: `BLOCK_H = max(16, next_pow2(group))` (line 185) pads the M dimension to 16 with only the query heads of one token. Spec rows are separate programs, so M is never batched across rows.
- FP8 dequant: `(x.to(fp32) * descale).to(q.dtype)` on both K and V (lines 289-290, 313-314). `k_descale` and `v_descale` are runtime floats, so the multiply cannot be folded.

Proposed changes:
a. **Query-row batching (biggest gain).** One program per (request, kv_head, chunk). Load each block's K and V once and compute all 8 spec rows x group heads as the M dimension, with per-row causal masks using each row's `query_position` (line 244). Bytes issued drop 8x. Grid drops from tokens x chunks to requests x chunks. Estimated: C16 28.7 -> ~8-10 us; C8 17 -> ~6; C4 10.9 -> ~5. Save ~19 / ~11 / ~6 us per layer. Risk: the 8 rows' selected block lists differ. Use the union of the lists with a per-row -inf mask (exact, since masked entries contribute 0). Dedupe in-kernel to cut the union size. Measure the union size on the real trace.
b. **Chunk count.** The `target_grid = 256` heuristic (`msa/triton.py:509-514`) gives 2 chunks at C16. Try 4 / 8 / 16 constexpr chunks, which recompiles per value. More chunks add merge traffic (C16, 16 chunks: 8 MB extra write+read, ~2 us). Without (a) this is worth ~3-8 us at C16. With (a) it matters less.
c. **FP8 dequant placement.** Fold `k_descale` into `scale_log2e` (line 271) and apply `v_descale` once to the final accumulator (line 324) instead of per element. Exact up to fp rounding order; saves two multiplies per element per block. Expected 1-2 us at C16.
d. **Cache hints.** Mark K and V loads (lines 132, 157, 280, 304) with `eviction_policy="evict_first"` or `.cg`, so they do not evict the index cache and weights from L2. Expected 0-2 us; check on GPU.

### F3. gluon scorer: about 30% of HBM peak, bandwidth-limited

Index bytes per layer. Per request, the scorer reads every visible block: 1024 blocks x 128 tok x 72 B (NVFP4 payload 64 B plus 8 B scales) = 9.4 MB per request. C16 (16 requests) = 151 MB = 18.9 us at 8 TB/s. Measured 64 us. Marginal rates: C4->C8 13.3 us for 36 MB (2.84 TB/s); C8->C16 25.3 us for 72 MB (2.98 TB/s). Bandwidth-limited at ~35% of peak.

The 8 spec rows are already batched in the MFMA N dimension (`indexer.py:125-130`), so no row-level reuse is missing.

Causes (inferred):
- `_load_nvfp4_rows` uses `BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])` (`indexer.py:49`), which loads 2 B per lane per (row, pair). Wider vector loads (16 B per lane for the 64 B packed row, one 8 B load for scales) should help. Estimate 1.5-2x on the bandwidth term: C16 64 -> ~35-40 us.
- Per block, `page = gl.load(table + block)` (line 141) is a dependent load before the K load. A double-buffered prefetch of the next block's page id and K tile hides it. Matters most at C4 (4 blocks per program).
- The scorer scans all 1024 visible blocks for each request, even though 99.9% prefix sharing means many requests point at the same physical index pages (not verified; prefix cache is in the scheduler, not traced). If block_table rows share pages, grouping requests with identical pages would cut index reads by up to 16x at C16 (conditional; up to ~-40 us at C16). This is the largest single potential win and needs a measurement of page-sharing on the real trace.

Validation: bitwise compare FP32 scores to the portable scorer (`tokenspeed-kernel/test/amd/gfx950/ops/attention/test_gluon_msa_nvfp4_indexer.py`, which compares against the reference at its line ~119-131). Requires ROCm; not runnable here.

### F4. Small-kernel fusions (per layer, x60)

- **store_index_k (4.5 us) into the indexer's norm/RoPE launch.** The normalized index key is already in registers in launch 1 (`prologue/__init__.py:252-263`). Write the FP4 row there using the same codec as `_quantize_fp4_kv_rows` (`ops/kvcache/triton.py:3849`) that `_gqa_fp4_quantize_store` (`prologue/triton.py:716`) already uses. Save ~3-4 us per layer. Risk: byte layout must match exactly; test with `tokenspeed-kernel/test/ops/test_msa_nvfp4_index.py`.
- **Two gqa_prologue launches into one (4.4 us each).** Both process the same tokens and positions. A single launch with grid (ceil(T/BLOCK_T), Hq+Hkv+Hidx) (plus a no-V variant for the index path, since `prologue/__init__.py:254-256` passes k as v) saves one launch floor and one read of positions and cos/sin tables. Save ~3-4 us per layer. Risk: low-medium; the kernel is shared with MHA/MLA, so add a separate entry point.
- **merge (4.1 us): tune first, then fuse.** Try `num_warps=1` at `msa/triton.py:591` (currently 4 warps for a 128-dim row with 2-16 chunks): expected 4.1 -> ~2.5 us, save ~1.5. Full fusion into the sparse kernel (last-arriving CTA per (token, kv_head) with an atomic counter, reading partials in fixed chunk order) saves ~3-4 us more. Exactness: fixed merge order keeps it deterministic. Risk: medium (counter reset under CUDA-graph replay; the AMD path has no PDL, `msa/triton.py:525`).
- **Quantize before o_proj.** Not located in the MSA path. The o_proj input quant probably sits in the MXFP8 linear path (`python/tokenspeed/runtime/layers/quantization/mxfp8_nvfp4.py`). If it is a separate launch, fusing it into the merge epilogue (write MXFP8 directly) saves ~3 us per layer. Not verified.

Combined fusion savings: ~13 us per layer, ~0.8 ms per step.

## 4. Summary of expected savings (per layer, to be confirmed on GPU)

| Change | C4 | C8 | C16 |
|---|---|---|---|
| topk num_warps quick win | -11 to -15 | -11 to -15 | -11 to -15 |
| topk restructure (replaces quick win) | -16 to -17 | -16 to -17 | -16 to -17 |
| sparse query-row batching | -6 | -11 | -19 |
| sparse FP8 dequant placement + hints | -1 to -3 | -1 to -3 | -2 to -4 |
| scorer wider loads + prefetch | -10 | -15 | -24 |
| scorer cross-request page dedupe (conditional) | 0 to -10 | 0 to -20 | up to -40 |
| store_index_k + gqa x2 fusion | -7 | -7 | -7 |
| merge tuning / fusion | -2 to -5 | -2 to -5 | -2 to -5 |

Per step (x60): topk alone ~0.7-1.0 ms; the full list is roughly 1.5-2.5 ms at C16 (MSA kernel time 7.8 ms per step at C16 before changes), before the conditional dedupe.

Priority order for end-to-end gain: (1) topk restructure or num_warps change, (2) scorer loads and prefetch plus page-sharing check, (3) sparse query-row batching, (4) store/gqa/merge fusions.

## 5. Validation plan

- **CPU (now):** no Triton execution. Write a torch reference for top-k (forced +inf, lower-index tie-break) and sparse attention (per-row causal mask, LSE merge). Check the new index math in pure Python/torch against it.
- **GPU (MI355X, later):**
  1. Top-k: compare selected sets with `_topk_with_padding` on random and tied scores for rows in {32, 64, 128, 256}; time num_warps in {1, 2, 4, 8} with rocprof.
  2. Sparse: bitwise-compare the batched kernel against the current one in BF16 and FP8 (fp32 accumulation order differs; expect max abs diff < 1e-3 after bf16 cast). Check the union size of selected blocks across spec rows.
  3. Scorer: FP32 scores bitwise identical to the current gluon kernel; log the physical page sharing from `block_table` on the real trace.
  4. End-to-end: same workload profile; per-layer MSA sum vs 73 / 93 / 130 us; greedy 64-token output must match the baseline.

## 6. Open items

- M3.1 per-rank KV head count, index head count, and Hq_local are not in repo configs (the test config uses 4 KV and 4 index heads). Byte figures use Hkv_local = 1 and 2.
- Whether requests share index pages (block_table) is not established from code. Prefix caching sits in `python/tokenspeed/runtime/engine/scheduler_utils.py` and `layers/attention/kv_cache/recipes/scheduler_bridge.py`, not traced.
- The o_proj quantize launch was not located.
- All lowering claims (tl.topk cost, scorer load width, num_warps effects) are inferred from source and the measured flat/linear scaling, not from ISA or rocprof.
