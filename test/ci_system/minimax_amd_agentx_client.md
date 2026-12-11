# AgentX worker initialization preflight

AgentX 1.0.14 creates its decoded-conversation cache in the asynchronous dataset
notification handler. A session credit can reach a worker before that handler
finishes, including the supported DatasetManager request path. The first cache
lookup then raises `AttributeError` before sending any inference request.

The fork replay harness moves cache creation into `Worker.__init__` and keeps
cache clearing when a dataset is configured. It verifies the exact upstream
source hash before applying the repair, records both hashes in
`agentic-client-repair.json`, and accepts an already repaired file. Unexpected
versions or source contents fail explicitly. The cache policy, per-session
cloning, dataset, prompts, scheduling, token limits and measurement remain the
AgentX 1.0.14 implementations.

A CPU preflight constructs a real worker and borrows a conversation before any
dataset notification. Only the absent DatasetManager network response is
substituted. Two sessions must receive separate mutable containers, preserving
the original conversation. The test reproduces the exception with the stock
wheel and passes after the repair. Setup runs it before loading the GPU model
and saves its JUnit result. Existing client-result auditing tests also run locally.

This is a recorded compatibility repair to the benchmark client, not a stock
unmodified-client result. It belongs only to the fork experiment, outside the
public MiniMax support PRs. Fresh GPU replay remains necessary for performance.

## Concurrency diagnostic

The workflow accepts `agentic_concurrency` 16, 32 or 64. C16 reduces queue
pressure while debugging cold-prefill latency; C64 is required for the SA
concurrency comparison. The server settings, complete trace corpus, warmup
policy and 3600-second measurement duration stay unchanged. Both the actual
client command and the result record the selected concurrency. Summaries
retain TTFT and end-to-end request latency in their exported units.

The prior C64 warmup had 57 successful requests followed by ten gateway
request deadlines at 1800 seconds, then the client reported empty streams.
The gateway deadline has not been extended. C16 is a diagnostic for queue
pressure, not a claim that the long-context prefill bottleneck is fixed.
