# MiniMax PR checks on MI350X

This fork-only manual workflow validates the pinned heads of #4803 and #4806
in sequence on `tokenspeed-mi350x-02`. Select `kernels`, then `serving`, then
`accuracy` after checking each result. It runs no performance or agentic workload.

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
The CPU evaluation client uses the repository's `uv` installation method with
a persistent download cache and a five-minute setup deadline before GPU admission.
MI355X is still required for the performance comparison.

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
