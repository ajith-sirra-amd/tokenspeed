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
