# MiniMax AMD execution diagnostics

The manual MiniMax AMD validation workflow accepts `decoding=target` or
`decoding=dspark`. DSpark uses the pinned checkpoint's `dspark/` directory,
three draft tokens, and greedy target verification. The same serving harness
can exercise eager, decode-graph, and prefill-and-decode-graph execution.

Start with the short `smoke` check. After generation and the three chat answers
pass, use `paths` to check repeated prefixes, streaming, mixed request lengths,
cancellation, and later generation. `profile` captures a short prefill/decode
sample; require actual GPU kernel events before interpreting kernel rankings.

DSpark reports actual draft, accepted-draft, and verification-round counters.
Mean accepted length includes one target bonus token per verification round.
Zero acceptance remains visible as a valid diagnostic result. No synthetic
acceptance is configured. A passed execution check does not establish output
parity, accuracy, or a performance improvement: those need separate validation
against target-only execution and a controlled benchmark.

Keep the target checkpoint, container digest, TP size, precision, execution
mode, and client workload fixed when comparing changes. Save the resolved
server command and raw metrics with each result. The workflow checks GPU
availability before loading the model and removes only its own container.

The small profiler probe compares eager launches with HIP graph replay in
fresh processes, with and without main-thread collector initialization.
It checks graph outputs numerically before capture. Device events from the
Torch event API can include GPU annotations; count only trace events with
`cat=kernel` when reporting the number of GPU kernels.

The `long_context` phase checks synthetic passkey retrieval at 32K, 128K and
256K input tokens, with the key near the start, middle and end. A repeated
256K prompt must also reuse at least 90% of its prefix. The server advertises
a 512K context limit, while these initial checks retain the existing bounded
655,360-token device cache. This is a prerequisite check for longer replay;
it does not establish support for every 1M request or agentic throughput.
Both forward-path runtime guards remain enabled.


### Native MXFP8 decode tile exploration

`gemm_check` validates candidate launch settings against a dequantized FP32
reference, including three graph replays with changed activations and split-K
counter reset checks. `gemm_tune` adds five timing rounds over graph-replayed
rotating weights with at least 512 MiB of distinct weight addresses. These
experiments call the existing kernel directly and do not change serving dispatch.

The four shapes come from the checkpoint's fused QKV/index projection, attention
output, shared gate/up, and shared down projections, with TP4 or TP8 partitioning.
The measured row counts are 32 and 256, covering full four-token verification
batches at C8 and C64. Other scheduler batch sizes and the dense draft FFN are
outside this initial sweep. Preserve `gemm-results.json` and its individual timing
samples; an isolated kernel improvement still needs serving and accuracy checks.
Use `gemm_check` on MI350X, then `gemm_tune` on MI355X for performance decisions.


### FP8 main KV experiment

This experiment branch selects `--kv-cache-dtype fp8_e4m3` in the serving harness.
The existing MSA path stores main attention keys and values in FP8; its sparse
index keys retain the model's BF16 dtype. The block drafter retains BF16 KV.
With this checkpoint's 60 sparse layers and one local KV head at TP4 or TP8,
main plus index KV payload drops from 46,080 to 30,720 bytes per token per rank,
excluding draft KV, alignment and other state. This saves one third of the
target KV payload, not half of total GPU memory.

Use serving checks, full GSM8K and long-context retrieval before performance
comparisons. The FP8 conversion changes numerics; kernel-level FP8 support alone
does not establish model accuracy. The workflow title marks this configuration
as `FP8 KV`, and each artifact retains the resolved server command. Runtime
kernels and the default user-facing TokenSpeed configuration are unchanged.
