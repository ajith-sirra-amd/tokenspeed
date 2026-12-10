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
