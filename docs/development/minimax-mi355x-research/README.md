# MiniMax-M3.1-Flash on MI355X: static optimization study

This directory records a static (no-GPU) study of MiniMax-M3.1-Flash decode on
MI355X (gfx950). It was built from the MI355X profiles and benchmark runs
already in the repository's Actions history, the open index-scoring PRs, and
the branch history. Nothing here was run on an MI350X/MI355X.

Read in this order:

1. [Summary and ranked action list](01-summary.md): what was found, what this
   branch changes, what is validated and what is not.
2. [Decode profile analysis](02-decode-profile-analysis.md): the corrected
   per-step kernel budget at C4/C8/C16 and how it was checked.
3. [Kernel findings](03-kernel-findings.md): per-kernel evidence (ISA, grids,
   rooflines) and the candidate changes, including the ones deliberately not
   made.
4. [MI355X notes](04-mi355x-notes.md): the hardware limits the analysis uses.
5. [GPU validation plan](05-gpu-validation-plan.md): exact checks and
   acceptance criteria to run on MI355X before any of this merges.
6. [Experiment ledger](06-experiment-ledger.md): what earlier runs measured,
   what was kept, and the dead ends not to repeat.

The `appendix-*.md` files are the unedited working notes behind the findings.
They contain provisional numbers (marked there) that the main documents
supersede.

## Status of this branch

Three code changes are committed on top of PR #4806's head. None has run on a
GPU.

| Change | Checked how |
|---|---|
| Visible-block Top-K for MiniMax decode (`msa/_triton/topk.py`) | Bitwise against the existing row Top-K in the Triton interpreter on 40 cases (ties, `-inf` holes, 1M-token width, topk 16/32); compiled offline for gfx950 |
| Next-page prefetch in both Gluon index scorers | Compiled offline for gfx950; the loop no longer opens with the dependent `vmcnt(0)` wait |
| MoE combine and shared add folded into the next all-reduce norm | Syntax, formatting and a gating unit test; the fused kernel is the one DeepSeek V3 already uses |

Everything else is a documented candidate with the evidence and the experiment
needed to decide it.
