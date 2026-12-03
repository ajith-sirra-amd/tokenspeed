# MiniMax AMD validation workflow

This working branch contains development-only runner workflows for validating
MiniMax-M3.1-Flash on AMD gfx950. The upstream support changes are maintained
on separate branches; this workflow is not part of the upstream support patch.

## Hardware and checkpoint

Select `runner_label=mi350x` or `runner_label=mi355x`. Each host admits one GPU
job at a time; runners on the same host share their GPUs. GPU admission requires
all eight devices below the existing 2 GiB allocation threshold. The workflow
never stops unrelated containers.

Use `model_cache` for the model mount and `model_path` for an existing flat
checkpoint directory. Checkpoint revision, source commit, selected image and
exact server/client commands are retained in the run artifacts. Use an image
digest to reproduce the dependency stack.

## Serving modes

Select `tp=4` or `tp=8` and an explicit `execution_mode`:

- `eager`: no graph replay.
- `decode_graph`: decode graph sizes 1/2/4/8/16/32/64, eager prefill.
- `full_graph`: the same decode sizes plus 512-token prefill graph buckets.

Serving uses the optional AITER MXFP8 expert provider and BF16 KV, without
speculation. Every serving job first validates kernels and templated chat
answers on a freshly started server. Startup is bounded to 15 minutes.

## Workflow operations

| Operation | Purpose |
| --- | --- |
| `inventory`, `prepare`, `stack` | Check host/model availability and prepare the dependency environment |
| `kernels`, `conversion`, `experts`, `runtime` | Validate numerical kernels, weight conversion, lifecycle and model construction |
| `smoke` | Complete short generation and known-answer chat requests |
| `accuracy` | Evaluate the first 32 GSM8K questions; an initial correctness gate, not a full-dataset claim |
| `benchmark` | Fixed 8192/1024 token-ID requests, 5734 shared-prefix tokens, 300-second submission per concurrency plus drain |
| `paths` | Bounded functional tests for streaming, cache reuse, mixed lengths at C8/C64, context rejection, disconnect retirement and recovery |
| `profile`, `profiler_probe` | Capture execution evidence and diagnose the collector |

`paths` does not run a throughput sweep. It requires actual cache counters and
stream termination; absent data does not count as success. When `full_graph`
is selected, it also requires prefill graph replay logs.

Profile reports require GPU kernel events from every selected TP rank in both
prefill and decode. CPU-only traces fail validation. Narrow JSON annotation
repairs preserve the raw trace and cannot recover missing GPU events.

The benchmark uses the stock `evalscope perf` client at version 1.15.1. Requests
must complete with the configured lengths. Reported throughput includes drain
time and divides by the selected TP size for per-GPU values. Input throughput
includes cached tokens. Synthetic prompts are not an accuracy workload.

## Reproducibility and cleanup

Artifacts include numerical test results, server command and logs, chat answers,
accuracy or benchmark records, path checks and any requested traces. The runtime
uses the pinned image's Torch/AITER/FlyDSL versions and separate writable caches.
Only the container named for the current run is cleaned up after completion or
cancellation. GPU numerical suites include repeated memory release/resume checks.
