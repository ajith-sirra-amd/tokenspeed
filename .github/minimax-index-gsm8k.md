# MiniMax index accuracy qualification

The `full GSM8K` phase uses the existing CI pipeline with a declarative evaluation
task. It starts fresh TP4 servers for pinned main and the Gluon candidate in
separate containers, reusing the image that passed kernel/runtime checks. Only
the verified Python source delta differs between them. The evaluation client
is isolated in its own environment and installed before GPU admission.

Both servers use FP8 KV cache and real greedy DSpark verification. The candidate
enables the packed NVFP4 index cache. All 1,319 GSM8K questions are evaluated;
saved answers are recounted and checked against the aggregate before applying
the 95% threshold. No synthetic acceptance, sample limit, performance benchmark,
or agentic workload is used. The source manifest, full answers, pipeline result,
server log, and recounted score are saved per arm.

This fork-only workflow targets `tokenspeed-mi350x-02` with label `mi350x-02`.
The standard AMD label inside the pipeline describes the execution environment;
it does not dispatch another runner. GPU admission must pass before each arm.
Do not stop unrelated workloads or retry while the node is known to be occupied.
