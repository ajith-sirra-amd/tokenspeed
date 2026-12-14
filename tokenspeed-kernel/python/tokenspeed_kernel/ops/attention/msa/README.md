# MiniMax sparse attention

The MSA indexer scores 128-token blocks and selects 16 before main attention.
The key-only index cache is separate from the main attention K/V cache.

`--msa-index-cache-dtype nvfp4` selects packed index rows. Each 128-channel
row stores 64 E2M1 bytes followed by eight E4M3 scale bytes, one scale per
16 channels. Even channels use the low nibble. This is 72 bytes per token,
compared with 256 for BF16 and 128 for unscaled FP8.

The store fuses conversion and scattering into one launch. It accepts BF16
or FP8 E4M3 source keys directly, without a materialized BF16 intermediate.
Scales round to E4M3 after clamping `amax / 6` to `[2^-9, 448]`; values round
to nearest E2M1 with ties to even. The shared KV codec defines exceptional
values and signed zero. The prefill and decode scorers unpack each tile in
registers and multiply against BF16 queries. They never expand the entire
cache in GPU memory. This reduces stored bytes; performance must be measured
because unpacking adds instructions. It is not an FP4 matrix-multiply path.

The runtime recipe owns the packed rows, so prefix reuse, page movement and
memory release use the existing cache machinery. The option does not change
main K/V storage, expert weights, or draft-cache precision. It is experimental
until full-model accuracy and cache-lifecycle checks pass. The BF16 default
and the existing NVIDIA leaves remain available.

Kernel tests cover byte-exact BF16/FP8 conversion, offsets beyond 2 GiB,
prefill selection, decode widths one and four, multiple index heads, graph
replay, and changing batch sizes without compilation.

The prefill scorer partitions visible key blocks across independent programs.
Each program owns a disjoint score range, so splitting requires no extra
reduction, buffer, or allocation. The split count is a power of two, capped at
16 and chosen from query-token tiles, local heads and the device's compute-unit
count. Query tiles still apply their own causal limit. Both BF16 and packed
readers use this scheduling; their numerical operations remain unchanged.
Tests compare every score against a single-partition launch under graph replay,
including partial pages, unequal request lengths, empty padded requests and
changing visible context. Key-partition bounds and runtime-scaled prefill
offsets use int64. A boundary regression evaluates the same device range
calculation near the int32 sequence limit, where a block-aligned exclusive
endpoint can equal 2**31, without scanning a giant cache.

### Index storage timing experiment

`test/ci_system/minimax_amd_fp4_index_probe.py` compares BF16 and NVFP4
index storage at 8K and 128K context, with one local index head (TP4 for
MiniMax). It exercises four-token decode and a total of 2048 prefill tokens,
using one or sixteen requests. Both arms use the same decoded key values;
sorted selected blocks must match exactly before timing.

Five rounds alternate the order of twenty graph replays per arm. The report
retains every timing and the median latency change. These are warm-cache
timings of the complete index operation (write, score and Top-K), not serving
throughput or evidence about the main KV cache. The standalone experiment
uses ordinary temporary Torch tensors; it does not change runtime allocations
or kernel selection.

### Narrow-query vector experiment

`_triton/vector_decode.py` is an experimental scorer invoked only by tests
and `test/ci_system/minimax_amd_fp4_index_vector.py`. Production dispatch is
unchanged. The candidate loads a compact page once, decodes it to BF16 in
registers, and reuses it for direct FP32 vector reductions across the local
query heads and tokens. It avoids padding a narrow query to a matrix tile;
its value depends on measured reduction and memory-access costs.

Reduction order changes, so qualification compares every score to an
independent FP32 reference (rtol/atol 2e-5), and requires exact selected block
sets in each tested case. This numerical tolerance is not a guarantee that
all possible near-tied scores select the same blocks. Full serving accuracy
remains required before any production use. Tests cover empty/ragged
requests, causal masking, forced blocks, changing graph lengths, runtime
query widths without recompilation, and cache addresses beyond 2 GiB.
No persistent runtime allocation or model precision setting changes.
