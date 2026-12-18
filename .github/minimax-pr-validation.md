# MiniMax PR checks on MI350X

This fork-only manual workflow validates the pinned heads of #4803 and #4806
in sequence on `tokenspeed-mi350x-02`. Select `kernels`, then `serving`, then
`accuracy` after checking each result. It runs no performance or agentic workload.

Each job records the exact source SHA and image, copies reviewed Python sources
into both the installed packages and image checkout, and refuses to allocate GPUs
when another process is present. Containers use the `ts-minimax` prefix; cleanup
only removes the current job's container. The cached model is mounted read-only.

Kernel checks include cache release/resume and require zero skipped tests.
Serving checks stage the checkpoint tokenizer and its exact chat template,
verify identical prompt tokenization, start fresh TP4 and TP8 servers, confirm the requested Gluon
provider, and verify prefix reuse. Accuracy uses all 1,319 GSM8K questions,
real DSpark acceptance, a 95% floor, and an independent recount of saved answers.
MI355X is still required for the performance comparison.
