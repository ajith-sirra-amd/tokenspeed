# Decode profile analysis (MI355X, TP4, 128K context)

Source: the decode-wait profile in Actions run 49545807663 (branch
`minimax-mi355x-decode-wait-probe`): TP4, 132096-token prompts, DSpark with
8 query rows per request, `--max-model-len 1048576`, FP8 KV, NVFP4 index
cache, gluon MoE. Each capture holds four decode forwards on each of four
ranks. All figures below are recomputed from the per-rank Chrome traces, not
copied from `kernel-summary.json`.

## 1. The headline number was a measurement artifact

`kernel-summary.json` reports `iris_lamport_residual_rmsnorm` as 45% of kernel
time at C16 (mean 220 us). That mean is dominated by six launches per rank
that last 2 to 34 ms each, all inside the first two layers of a forward:

| Concurrency | Lamport launches per rank | Launches over 1 ms | Their share of Lamport time | Steady mean (excluding them) |
|---|---|---|---|---|
| C4 | 480 | 6 to 7 | 93 to 95% | 9 to 12 us |
| C16 | 480 | 6 | 89 to 92% | 19 to 20 us |

The long launches sit at layers 1 to 5 of each forward on every rank, with
different durations per rank. That is the signature of ranks entering the
first all-reduce of a forward at different times while the Lamport kernel
spins until the slowest peer arrives, not of a slow kernel.

They are not part of normal decode. Measured fixed-wave throughput with an
acceptance length of 4.04 gives a wall time per step of 17.0, 21.5 and 31.2 ms
at C4, C8 and C16, so four steps take about 68, 86 and 125 ms. The C4 trace
spans 170 ms for its four steps (232 ms at C16). The per-rank sum of kernels
shorter than 2 ms is 18.3, 22.7 and 31.0 ms per step, which matches the
measured step time to within a few percent. The difference between the trace
span and the real step time is the stalls. Unprofiled throughput does not
include them, so they most likely come from the capture window itself (ranks
start recording at different instants and the first Lamport launch absorbs the
offset). This is an inference from the arithmetic, not something the trace
proves: confirming it needs the same four-step window captured at a different
point in a run, which the GPU validation plan lists. Two consequences if it
holds:

- The steady-state budget below is the budget of an unprofiled step, and there
  is no large block of idle time or skew left to recover in serving.
- Optimizing the Lamport kernel against the 45% figure would have chased an
  artifact. Its steady cost is 7 to 8% of a step.

The earlier planning notes (the experiment ledger's "promising leftovers"
item 1, and the first draft of the GEMM appendix, which asks whether the
stalls recur in steady decode) read the 45% figure as a kernel or serving
problem. The step-time cross-check answers that question: they do not recur.

Earlier planning notes (the experiment ledger's "promising leftovers" item 1
and the first draft of the GEMM appendix) read the 45% figure as a Lamport
kernel problem. This document supersedes that reading.

## 2. Corrected per-step kernel budget (rank 0, ms per decode step)

| Category | C4 | C8 | C16 | Per-call mean at C16 |
|---|---:|---:|---:|---:|
| MXFP8 decode GEMM (4 per layer) | 3.00 | 3.72 | 6.00 | 22.7 us |
| MoE stage 1 | 2.17 | 3.01 | 4.66 | 65.7 us |
| MSA index scorer | 1.52 | 2.32 | 3.84 | 64.1 us |
| Lamport all-reduce + norm (steady) | 1.28 | 1.90 | 2.39 | 20.2 us |
| PyTorch elementwise (many) | 1.82 | 1.91 | 2.12 | 6.8 us |
| MoE stage 2 | 1.11 | 1.45 | 1.96 | 28.1 us |
| Sparse decode attention | 0.66 | 1.02 | 1.72 | 28.7 us |
| Iris all-gather | 0.35 | 0.69 | 1.36 | 20.7 us |
| MXFP8 quantize (4 per layer) | 1.19 | 1.18 | 1.19 | 4.5 us |
| MSA block Top-K | 1.16 | 1.16 | 1.16 | 19.4 us |
| Router GEMM (hipBLASLt) | 0.95 | 0.96 | 1.09 | 16.0 us |
| NCCL | 0 | 0.45 | 0.61 | 46.8 us |
| Total (steady kernels) | 18.3 | 22.7 | 31.0 | |

Three observations drive the ranking in [the summary](01-summary.md):

- **Launch-floor kernels are a large share of a step.** Kernels of 7 us or less
  account for 56 to 63% of all launches (about 2,000 kernels per rank per
  step) and 16 to 31% of step time (5.1 to 5.7 ms). On gfx950 a kernel that
  does almost no work still costs about 4.4 to 4.5 us end to end; the
  quantize launches (4.5 us, every concurrency) and the Top-K are the clear
  cases. Fusing small launches therefore pays at every concurrency, and most
  at low concurrency.
- **Top-K and the quantizers do not scale with batch.** Both are flat across
  C4 to C16. They are latency, not bandwidth, so their share is largest where
  the user's serving targets (small concurrency) sit.
- **The scorer, sparse attention, MoE stage 1 and the GEMMs scale with batch.**
  At C16 those four are 56% of the step.

About 8 to 10% of the period between forwards (4.3, 5.0 and 6.7 ms at C4, C8,
C16) is the draft model, verify and sampling work after the last target
layer: a 63 us softmax per sampling row group, a chain-verify kernel of 80 us,
the draft's own GEMMs and all-gathers, and a long tail of PyTorch elementwise
and index kernels. It is outside the target layer stack and was not studied
here beyond noting it.

## 3. What a layer looks like

A MoE layer at C16 (rank 0, steady) is 26 launches and about 424 us. In order:
quantize, QKV GEMM, two prologue launches, index-key store, index scorer,
Top-K, sparse decode, merge, quantize, o_proj GEMM, Lamport (all-reduce +
residual + norm), fp32 router cast, router GEMM, expert routing, prep, MoE
stage 1, stage 2, combine, quantize, shared gate/up GEMM, SwiGLU, quantize,
shared down GEMM, shared-expert add, Lamport.

Per-kernel counts per layer match: four MXFP8 GEMMs and four quantizers, two
prologue launches, one each of the index kernels, two Lamport launches.

## 4. Caveats

- Rank 0 only for the per-kernel means; the other ranks agree within a few
  percent on the steady kernels.
- The profile ran with Proton on, which the same run measured at 3 to 5%
  throughput overhead; ratios between kernels are more trustworthy than
  absolute step times.
- The shapes of the MXFP8 GEMMs are not recorded in the artifacts. Sizes used
  elsewhere in these documents come from the repository's tuning branch and
  the published model configuration and are labelled where used.
- This is one workload (128K, fully shared prefix, DSpark acceptance 4.04).
  Short-context decode has a different mix: the scorer and sparse attention
  shrink with context, so the fixed-cost kernels matter more.
