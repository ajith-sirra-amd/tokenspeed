# MiniMax index performance qualification

Fork-only harness; excluded from the source PRs. Uses one built ROCm environment
and pins main, packed-cache and Gluon-scorer source. The only differences are
the tracked Python files in the two source commits. Each disposable container
installs the selected files, verifies SHA-256 hashes, removes candidate-only
files for the main control and clears affected bytecode. Every arm starts a
fresh TP4 server; compiled dependencies and the model are identical.

Measure main, cache, scorer, then main again. Use five measured waves at C4/C8/C16 for
8K/1K with 70% shared input prefixes and 128K/1K with fully warmed prompts.
The latter isolates long-context decode and must be labeled as fully warm.
Record actual prefix reuse, input/output TPS, TTFT, TPOT, all response token
counts, GPU samples and the selected kernel. Reuse the Triton cache to avoid
recompiling unchanged kernels.

DSpark uses the validated seven draft steps / eight draft tokens and synthetic acceptance length 4.04
in every arm. These are performance measurements, never accuracy evidence.
No agentic workload is run. TP4/TP8 serving correctness and full GSM8K are
separate checks. A difference from the historical experimental checkpoint is
intentional: these measurements qualify the prepared source PRs.

The host admission gate rejects occupied GPUs. Container cleanup is restricted
to this run's ts-minimax name. Overall measurement time is bounded at 75 minutes.

Five waves screen all workload/concurrency points within the GPU reservation.
Use the main repeat to detect drift and add targeted repeats only if the observed
variance or uplift needs resolution. Do not extend every point indiscriminately.

Use the upstream greedy synthetic verifier in all arms. The experimental Triton
sampled-draft verifier is outside the prepared PR stack and is not used here.

Each comparison now has its own Actions step and uploads its measurements
before the next server starts. The `Gluon and main repeat` phase resumes a
comparison whose main/cache results have already completed; keep both run links
and check the image, source and checkpoint fingerprints before combining them.
GPU admission polls every 10 seconds during cleanup, with the same 120-second
limit and ownership/memory checks.

The `prefill split validation` phase tests a separate experimental source revision
that partitions packed-cache prefill key blocks. It first runs the index-kernel
suite, including exact ragged-score and graph-replay checks, and starts a fresh
server only if those pass. Workloads and server settings match the completed
main/cache/Gluon comparison. Keep the experiment out of the public PR branches
until GPU correctness, throughput and full-model accuracy have been reviewed.

`serving TP4 TP8` qualifies fresh servers with real greedy answers and long-prefix
reuse; `full GSM8K` uses the existing YAML/pipeline with all 1,319 questions and
a 95% floor. Select the exact source arm explicitly. GSM8K uses real DSpark
acceptance, never synthetic acceptance. Both modes reuse the measured image
and verify the source overlay and checkpoint. Serving checks use eight GPUs;
accuracy uses four. All cleanup is restricted to this run's ts-minimax container.

The full main evaluation in run 50034201297 finished with 1,278/1,319 correct.
Its post-processing failed because EvalScope serializes reasoning/text content
as blocks. The auditor now accepts both text strings and text blocks while
rejecting empty final answers. Candidate accuracy runs copy and recount the
saved baseline evidence, preserving its run ID without repeating GPU inference.

The `PR accuracy and throughput` phase validates scorer source `2e69b00ed5ef66018f2c6ed06af282c05d6a88bb`: full 1,319-question GSM8K with real speculative acceptance, then TP4 fixed-length throughput with synthetic acceptance length 4.04. Both steps run sequentially on the same MI355X runner. This is the NVFP4-storage/BF16-scoring baseline, not the native MXFP4 experiment.

The arm installer updates both installed package files and the image checkout. Kernel-test conftest prepends that checkout to the Python import path; leaving it stale tests a different revision from the server. Each run records both source roots and SHA256 hashes.
