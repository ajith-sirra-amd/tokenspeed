# MiniMax PR checks on MI350X

This fork-only manual workflow validates the pinned heads of #4803 and #4806
in sequence on `tokenspeed-mi350x-02`. Select `qualify` to run kernel checks,
fresh TP4/TP8 serving, and full accuracy for both heads; fixed-length A/B runs
automatically only after both pass. Individual phases remain available. No
agentic workload runs here.

Select one PR when only that candidate needs a retry. `setup_run` reuses an
existing immutable image and cached evaluation client; the installer still
verifies that native engine sources match. Results use a separate directory
for every Actions attempt, preserving earlier evidence and allowing serving
checks to create fresh output directories on retries.

Each job records the exact source SHA and image, copies reviewed Python sources
into both the installed packages and image checkout, and refuses to allocate GPUs
when another process is present. Containers use the `ts-minimax` prefix; cleanup
only removes the current job's container. The cached model is mounted read-only.

Kernel checks include cache release/resume and require zero skipped tests.
Serving checks fetch only the missing chat template from the pinned model
revision, verify its SHA256, and stage it with the checkpoint tokenizer. They
verify identical prompt tokenization, start fresh TP4 and TP8 servers, confirm the requested Gluon
provider, and verify prefix reuse. Accuracy uses all 1,319 GSM8K questions,
real DSpark acceptance, a 95% floor, and an independent recount of saved answers.
A GitHub-hosted CPU job builds an offline EvalScope wheelhouse and caches the
pinned GSM8K train/test data. A CPU-only container on MI350X installs matching
Triton/SMG packages and rebuilds the engine from the reviewed source, then creates
one immutable image shared by all GPU phases. This avoids dependency resolution
on the GPU validation path and keeps native bindings aligned with the Python code.
MI355X measurements remain separate from these MI350X percentage comparisons.

## Fixed-length A/B

The optional `ab` phase measures MI350X TP4 only: 8,192 input tokens, 1,024
output tokens, approximately 70% shared prefix, C4/C8/C16, and five measured
waves after warming each shape. Six fresh servers reverse the order:
BF16, NVFP4, MXFP4, MXFP4, NVFP4, BF16. The first two modes use the exact
#4803 head; MXFP4 uses the exact #4806 head. The control is #4803 with the
new feature disabled, not a measurement of current upstream main.

All arms use the same checkpoint, image, requests, TP4, FP8 K/V, token capacity,
and synthetic DSpark acceptance 4.04. Synthetic acceptance is only for timing;
accuracy uses real acceptance. Record actual cached-token counts, per-wave
throughput, prompt hashes, GPU samples, and provider selection. Compute uplift
from total output tokens divided by total measured time, and report repeat
drift. These measurements support MI350X claims only; MI355X remains separate.
