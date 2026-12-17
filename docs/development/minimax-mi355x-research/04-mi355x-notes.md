# MI355X (gfx950, CDNA4) limits used in this study

Values marked "repo" come from the repository's own measurements or comments;
"spec" are published AMD figures I did not re-measure; "derived" are my
arithmetic from those.

## Machine

| Item | Value | Source |
|---|---|---|
| Compute units | 256 (8 XCDs of 32) | repo (`_xcd.py`, router launch heuristics) |
| Wave size | 64 | repo |
| LDS per CU | 160 KB | repo (`max_shared_memory_per_sm` in the Gluon tuning notes) |
| L2 | 4 MB per XCD, not shared across XCDs | spec; repo comments on cross-XCD partials |
| HBM3E | 288 GB, 8 TB/s peak | spec |
| Streaming read, cold 1 GB BF16 | 4.2 TB/s without the non-temporal hint, 5.8-5.9 TB/s with it | repo (`ops/README.md`, "Cache hints") |
| Dispatch order | program `i` goes to XCD `i % 8` | repo (`_xcd.py`) |

The repository's measured cache-hint rule matters for every kernel here:
a stream read once should load non-temporal; data several programs re-read
should keep the default policy.

## What the numbers imply for decode

- **Launch floor.** A kernel with no real work costs about 4.4-4.5 us end to
  end in the profile (the quantizers, the index-key store, the second
  prologue launch). With about 2,000 launches per rank per step, fusion and
  launch removal is a first-order lever, worth more at low concurrency.
- **One wave per program is enough for small reductions.** A single 64-lane
  wave reduces 1,024 values with a handful of cross-lane operations and needs
  no LDS or barrier. The block Top-K added on this branch compiles to zero
  barriers and zero LDS at one wave; the existing row Top-K compiles to 39
  barriers at eight waves.
- **A dependent global load costs a round trip.** Each scorer program walks a
  few blocks, so a page-table load that gates every block's key loads sits on
  the critical path once per block. Loading it one iteration ahead removes
  the wait from the loop head (confirmed in the generated ISA).
- **Grid fill.** 256 CUs means a grid below 256 programs leaves CUs idle and a
  grid a little above 256 runs in two uneven waves. The heuristic decode GEMM
  config yields 160-192 programs for the MiniMax projections (62-75% of the
  CUs); see [kernel findings](03-kernel-findings.md).
- **Scaled MFMA.** `v_mfma_scale_f32_16x16x128_f8f6f4` consumes FP4 keys and
  FP8 queries with hardware scale application, which is what the MXFP4 index
  scorer uses. The generated loop for that scorer has two such MFMAs and two
  16-byte key loads per block; the NVFP4 scorer, which converts FP4 to BF16 in
  registers, has 32 conversions, 32 BF16 packs and 8 MFMAs per block.

## Roofline arithmetic used

Bytes are what a kernel must read; the time is bytes over 5.5 TB/s
(a realistic streaming rate from the repo's measurement), not the 8 TB/s peak.

- Index scorer, per layer: 1,024 visible blocks x 128 tokens x 72 B (NVFP4
  payload plus scales) = 9.4 MB per request; 151 MB at 16 requests, 27 us at
  5.5 TB/s. Measured 64 us at C16, about 2.4 TB/s, if no two requests share
  physical index pages.
- Top-K: 128 rows x 1,024 live columns x 4 B = 0.5 MB, far under 1 us of
  bandwidth. The 19.4 us measured is entirely per-program latency.

## What I could not establish

- The model's exact per-rank head counts and the projection shapes are not in
  the artifacts or the repository, so byte counts for the attention and GEMM
  kernels are not stated as facts. The published configuration lists hidden
  size 6144, 60 layers, 128 routed experts with 4 active, 64 query heads,
  4 KV heads and 128-wide heads; I could not fetch the file directly, so these
  came from a search snippet and are provisional.
- Whether concurrent requests share physical index pages (it depends on the
  prefix cache). If they do, the scorer reads that data once per layer per
  request when it could read it once.
