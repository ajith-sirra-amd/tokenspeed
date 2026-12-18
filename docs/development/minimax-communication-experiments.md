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
   both fused Iris variants: cached BF16 gain and the proposed FP32 offset.
   Time graph replay on every rank and report the
   slowest rank. Capture 20 operations per graph to amortize host submission,
   and include identical input reset copies for all routes. These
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


## Current provider review

The completed 8K fixed-length run selects
`gluon_mxfp8_precomputed_moe_apply_gfx950` for experts and sets
`comm_fusion_max_num_tokens=2048`. The general fused Gemma path can therefore
already serve the draft if its preparation succeeds. The old profile's
unfused RCCL timings do not establish a speedup over the current build.

The second proposal, deferred MoE combine, also needs adaptation:

- Current expert down projections produce FP32 route rows. The provider
  explicitly does not support deferred finalize.
- Current combine masks invalid IDs before reading route storage, multiplies
  and adds in FP32 slot order with contraction disabled, then rounds to BF16.
- The existing Iris deferred combine expects BF16 route rows and uses FMAs.
  It cannot consume the current FP32 rows by changing a capability flag.

Prepare a separate FP32-route Gluon epilogue, retaining invalid-ID masks,
separate multiply/add, routed-output BF16 rounding, and the shared-expert add
before reduction. Test repeated IDs, invalid uninitialized rows, cancellation,
shared/no-shared, changed batches and TP4/TP8 graph replay. Include staging
cost in timing and prove real-model accuracy before enabling it.

## Validation status

The source and harness pass full-repository pre-commit checks. The first
[communication run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/50273248508)
stopped at host admission because GPUs 4 and 7 were occupied, before the test
container launched. No GPU correctness or latency result exists for this
candidate yet. Other processes were left running; retry requires an idle node.
