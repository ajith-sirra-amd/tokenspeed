# MiniMax on AMD: validation and reproduction

This is the evidence and reproduction companion to the
[execution guide](minimax-amd-execution-guide.md) and
[vLLM versus TokenSpeed comparison](minimax-vllm-vs-tokenspeed.md).
Read the execution guide first, the comparison second, and this record when
reproducing a configuration or assessing a support claim.

The documentation records an audit performed on December 7, 2026. It is a
snapshot of pinned implementations and completed runs, not a live CI dashboard.
The documentation branch does not enable additional runtime features.

## Source revisions

| Item | Revision or reference |
| --- | --- |
| Audited TS source | [`8cfed308eef2b7b738581156b32760a70c677221`](https://github.com/ajith-sirra-amd/tokenspeed/commit/8cfed308eef2b7b738581156b32760a70c677221) |
| Upstream base of audited source | `0e7c82af5597d2687417cdde36f6da68c3441355` |
| Attention configuration fix | [PR #4305](https://github.com/lightseekorg/tokenspeed/pull/4305), head `69ecd7e969aad1285605bb733dc72170137d4dd0` at audit |
| AMD model support | [PR #4306](https://github.com/lightseekorg/tokenspeed/pull/4306), head `b5c7c046f0eaa3fc46a3b420b988865b758aceeb` at audit |
| Combined implementation and validation workflow | [PR #4304](https://github.com/lightseekorg/tokenspeed/pull/4304), head `8cfed308eef2b7b738581156b32760a70c677221` at audit |
| SA reference | [Run 45233004275, attempt 1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45233004275/attempts/1), single-instance TP4 results |

The AMD support PR depends on the attention fix. The combined PR overlaps that
pair; it is not an additional independent optimization to stack on top. At the
audited revisions, production runtime/kernel changes and regression tests in
the combined validation tree match the focused pair applied together. Harness
and documentation differences are separate from that equivalence.

Use the [pinned model recipe](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/recipes/minimax-m3-1.md)
for installation and supported provider details. An unmodified older `main`
checkout should not be assumed to contain these support changes.

## What the AMD support adds

- A registry-selected `aiter_mxfp8` expert provider restricted to AMD gfx950.
- One-time canonical NVFP4 expert-weight conversion to MXFP8, including scale
  handling and AITER weight/scale layout preparation.
- MiniMax's generalized SwiGLU semantics: alpha 1.702, clamp 7 and up offset 1.
- Index-query head replication consistent with KV-head replication at TP8.
- Correct MHA configuration for dense leaves of the MSA attention backend.
- Numerical and serving validation for the supported path.

MI350X and MI355X share gfx950, so this provider applies to both. The selected
provider requires EP1; the validated parallelism here is TP4/TP8. Native AMD
FP4 expert execution, DSpark, multimodal inputs and long-context serving beyond
the recorded checks are not established by these results.

The new expert provider cannot be selected on NVIDIA. NVIDIA's existing native
NVFP4 admission remains unchanged, while the attention-configuration and
index-head fixes affect shared model code. NVIDIA GPU regression coverage is
still needed; source-level isolation is not a performance guarantee.

## Completed validation

| Test | Evidence | Result and limits |
| --- | --- | --- |
| Fresh MI350X TP8, prefill and decode graphs | [47753581538](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47753581538) | 64 kernel/model tests, 3 chat-answer checks, 8 serving checks passed. No new throughput benchmark or full accuracy evaluation. |
| Earlier MI355X TP4, full graphs | [47148718646](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47148718646) | 64 kernel/model tests, 3 chat checks and 760 benchmark requests passed. Earlier upstream base. |
| Earlier MI355X TP4 full GSM8K | [47159682435](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47159682435) | All 1319 questions; strict 1271/1319 = 96.3609%, flexible 1270/1319 = 96.2851%. |
| Earlier MI355X TP8 full GSM8K | [47167031286](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47167031286) | All 1319 questions; strict 1279/1319 = 96.9674%, flexible 1278/1319 = 96.8916%. |

The fresh TP8 serving checks cover repeated-prefix reuse, streaming,
mixed-length requests at C8/C64, context-limit rejection, disconnect retirement,
subsequent generation and prefill graph replay. The repeated 8K prompt achieved
98.4375% prefix reuse. Both runtime guards were `error`; all eight schedulers
exited with code zero and container cleanup passed.

Mixed-length requests do not imply mixed prefill/decode batching: the resolved
configuration had `enable_mixed_batch=False`. Likewise, successful text answers
do not establish MiniMax-specific tool-call or reasoning-field parsing parity.

The full GSM8K evaluations used five-shot prompting, greedy decoding, a
16384-token output cap and a pinned evaluator/task. Their scores predate the
refreshed upstream base used by the fresh MI350X check. Preserve this distinction
when describing accuracy coverage.

## Validated TS command

Use a complete canonical `MiniMaxAI/MiniMax-M3.1-Flash` snapshot. The fresh
validation used revision `ce7f4df87d2e05262f5775f373dac4772f134041`. Replace the
example path with its actual location and preserve HF cache blob symlinks if
mounting a snapshot directory.

```bash
export TOKENSPEED_JIT_COMPILE_CHECK=error
export TOKENSPEED_DATA_PLANE_SYNC_DEBUG=error
export AITER_FLYDSL_FORCE_REDUCE=1

ts serve /path/to/MiniMax-M3.1-Flash \
  --served-model-name minimax-m3.1-flash \
  --tensor-parallel-size 8 \
  --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --attention-backend triton --moe-backend aiter_mxfp8 \
  --max-model-len 10240 --max-total-tokens 655360 \
  --max-num-seqs 64 --chunked-prefill-size 512 \
  --prefill-graph-max-tokens 512 \
  --prefill-graph-capture-token-sizes 512 \
  --max-cudagraph-capture-size 64 \
  --cudagraph-capture-sizes 1 2 4 8 16 32 64 \
  --allow-reload-forward --enable-nan-detection --trust-remote-code \
  --host 127.0.0.1 --port 8080 \
  --enable-prefix-caching --disable-kvstore \
  --enable-metrics --metrics-port 8081
```

The runtime was installed into a ROCm dependency image. The server executable
is `ts serve`; using a vLLM base image for dependencies does not make the running
engine vLLM. See the pinned
[runtime installer](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/test/ci_system/minimax_amd_install_runtime.sh)
and [runtime image recipe](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/test/ci_system/minimax_amd_runtime.Dockerfile)
for dependency setup rather than assuming any ROCm environment is equivalent.

## Clients and measurement

The throughput client is **`evalscope perf`**, pinned to EvalScope 1.15.1.
The [benchmark wrapper](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/test/ci_system/minimax_amd_benchmark.py)
generates the token-ID workload, records the exact invocation and collects
server counters. The [serving-path client](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/test/ci_system/minimax_amd_paths.py)
uses bounded functional checks instead of a throughput sweep.

Historical fixed-length measurements used 8192 input tokens, 1024 output
tokens, 5734 shared-prefix tokens and 300 seconds of submissions at each
concurrency, followed by request draining. Throughput includes the drain time.
Measured prefix reuse was about 69.995%, distinct from the repeated-prompt
serving check's 98.4375%.

The later MI355X TP4/full-graph C64 point reached 1885.2177 output tokens/s,
or 471.3044 per GPU. SA's TP4 C64 reference reports 3150.1185 total and
787.5296 per GPU. The 59.85% ratio compares different workloads, cache reuse,
weight/KV precision and speculative policies; it does not isolate engine speed.

See the [full comparison](minimax-vllm-vs-tokenspeed.md#7-configuration-and-throughput-differences)
and [exact SA server command](minimax-amd-execution-guide.md#exact-sa-reference-command).
SA's configured synthetic DSpark acceptance must not be presented as naturally
measured acceptance or used to derive target-only TPS by simple division.

## Checks for future changes

1. Verify the intended provider and kernels are selected at both TP4 and TP8.
2. Compare numerical output against appropriate references, preserving routing,
   scale, activation, cache-layout and partial-RoPE semantics.
3. Check graph replay, prefix reuse, batching, streaming and cancellation.
4. Exercise affected memory release/resume paths, including repeated cycles
   and allocations introduced by warmup or workspace growth.
5. Rerun full accuracy when a change affects numerical behavior. Add retrieval
   tests at actual supported context lengths for attention/cache changes.
6. Use valid GPU kernel traces to motivate optimization, then controlled
   MI355X end-to-end measurements to demonstrate improvement.

NIAH is useful for long-context retrieval behavior, but it does not replace
GSM8K or certify general model accuracy. No universal MiniMax GSM8K floor or
mandatory NIAH prerequisite was found in the TS contribution guidance inspected
for this audit; maintainers may request model-specific validation.
