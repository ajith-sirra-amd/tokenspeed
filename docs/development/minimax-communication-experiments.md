# MiniMax draft communication experiments

Research branch based on validated source `7f35d96e1`. GPU results are pending.
These changes are separate from the packed-index PR branches.

## First experiment: reduce and normalize in one launch

Each GPU holds one partial result. All-reduce adds those partials and gives
the sum to every GPU. The next operation adds the residual and normalizes
it. The prepared Iris Gluon kernel can do these operations in one launch.
The DFlash and DFlash2 callers currently exclude Gemma RMSNorm, used by
MiniMax DSpark, because its scale is `1 + weight` instead of `weight`.

This experiment passes the model's constant `weight_offset` into the Gluon
epilogue. It adds the offset **in FP32**, after loading the original weight.
It needs no cached gain tensor. Preparation eligibility, row capacity and
the NVIDIA fallback stay the same. Offset zero preserves ordinary RMSNorm.
The model-constant offset may specialize the kernel; live row counts must not.

For one channel, after the group reduction:

`total = BF16(sum of rank partials in FP32) + residual`

`output = BF16(total / sqrt(mean(total²) + epsilon) * (FP32(weight) + offset))`

The residual output is `BF16(total)`. The sum of squares can differ in its
reduction order from the standalone norm. RCCL can also sum ranks in a
different order; a microbenchmark cannot establish unchanged model accuracy.

## Validation sequence

1. TP4/TP8 distributed tests: ordinary RMSNorm regression, Gemma output
   against an independent reference and an explicit FP32 gain, both draft
   callers, rows 1/7/8/32/64/128, widths 4096/6144, graph replay after weight
   updates, restored mailboxes and no new JIT variants as row counts change.
2. Short MI350X microbenchmark: RCCL + Gemma norm, Iris + Gemma norm, and
   fused Iris + Gemma norm. Time graph replay on every rank and report the
   slowest rank. Include identical input reset copies for all routes. These
   are isolated timings, not serving throughput.
3. Fresh-server trace: prove the intended kernel executes in MiniMax's
   actual DSpark path and count remaining RCCL calls. Another prepared fusion
   can serve some batches; an old profile does not prove the current fallback.
   Verify the current 16 MiB logits gather window too.
4. Real DSpark acceptance, full GSM8K and memory release/resume, followed by
   fixed-length serving A/B with identical requests and alternating order.
   Synthetic acceptance alone cannot validate an altered draft path.

MI350X is for short tests, correctness and fixed-length relative comparisons.
MI355X testing requires renewed permission. No agentic run is scheduled here.
Admission rejects foreign GPU workloads. Every container uses the
`ts-minimax` prefix and a bounded deadline.

## Next communication candidates

| Priority | Candidate | Required evidence |
| --- | --- | --- |
| 1 | Gemma draft all-reduce + norm | Tests and serving trace above; real token acceptance must hold up |
| 2 | MoE combine/shared-add fused into the following reduction | Preserve both BF16 rounding points; confirm deferred-finalize support; measure the 57 MoE layers |
| 3 | Lamport chunk/warp geometry | TP4/TP8 residency analysis, bounded deadlock checks and repeated latency trials |
| Audit | Logits all-gather launch count | The 16 MiB window is already in the baseline; do not count it as a new patch |

The old profile's estimate of 0.3–0.5 ms saved per step is a hypothesis,
not a measured gain. If a candidate accelerates fraction `f` of a step by
factor `s`, the ideal step speedup is `1 / (1 - f + f/s)`. Fresh kernel
measurements and end-to-end results are needed before projecting a gain.
