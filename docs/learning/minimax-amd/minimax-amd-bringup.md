# MiniMax on AMD: validation and reproduction

This is the practical companion to the
[execution guide](minimax-amd-execution-guide.md) and
[vLLM versus TokenSpeed comparison](minimax-vllm-vs-tokenspeed.md).
Read the execution guide first, the comparison second, and this record when
reproducing a configuration or assessing a support claim.

The implementation audit below records December 7, 2026. The PR structure
and review lessons were updated on December 8. Pinned results remain tied
to their recorded revisions; this is not a live CI dashboard.
The documentation branch does not enable additional runtime features.

Think of this file as the restaurant's recipe card and inspection record.
The learning guide explains how the kitchen works; this file records which
version was inspected, what passed, and how to reproduce its settings.

- Start with [completed validation](#completed-validation) to see what works.
- Use the [TS command](#validated-ts-command) or [SA command](#exact-sa-reference-command)
  when reproducing a setup.
- Read [clients and measurement](#clients-and-measurement) before comparing numbers.

## Current PR structure

For the plain-language version, read
[what each of the four PRs changes](minimax-amd-pr-overview.md).

- [#4305](https://github.com/lightseekorg/tokenspeed/pull/4305): the shared MSA
  dense-leaf configuration fix.
- [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306): AMD model/kernel
  support, dependent on #4305 and the shared AMD setup in #4366.
- [#4366](https://github.com/lightseekorg/tokenspeed/pull/4366): shared HIP/HSA
  library setup and the HIP build of memory saver, extracted from #4306.
- [#4304](https://github.com/lightseekorg/tokenspeed/pull/4304): CI only, dependent
  on the support and AMD setup PRs. Its declarative YAMLs cover unit tests,
  full accuracy and TP4 fixed-length performance, using
  shared runner labels, `pipeline.py`, the existing dispatcher and EvalScope. The custom
  workflow and duplicated runtime changes were removed.

Think of the model as the engine and CI as the inspection sheet. A reviewer
should be able to review the inspection sheet without learning another
workshop's tools or inspecting another copy of the engine.

Hardware eligibility belongs to the kernel registry. The mixed MXFP8/NVFP4
configuration inherits the common MXFP8 loader baseline, and the selected
expert provider checks hardware and operation requirements during model
construction. Think of the runtime as ordering a calculation and the registry
as choosing a machine that can perform it. An NVFP4 checkpoint describes how
weights are stored; the selected provider decides whether to compute directly
in NVFP4 or convert those weights to MXFP8. Unsupported providers fail before
checkpoint weights are loaded.

Fresh standard-AMD-stack qualification and its current results are tracked in
[#4304's validation record](https://github.com/lightseekorg/tokenspeed/pull/4304).
Full GSM8K uses EvalScope 1.11.1's standard four-shot prompts. Fresh MI350X
[TP4 validation](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48017916076)
scored 1275/1319 (96.664%), and
[TP8 validation](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48019667124)
scored 1280/1319 (97.043%). Both include every question, and the saved answers
independently reproduce both scores. The shared task runs post-submit or
manually with a 95% accuracy floor. Think of that floor as a smoke alarm for
regressions, not a target to lower accuracy toward: it leaves at least 1.66
percentage points below these measured results. The older lm-eval scores
below use different prompts and do not establish this threshold.

### Current MI355X validation

The combined current runtime, kernel and shared setup implementations passed
MI355X qualification at revision `39786e7d570f18d7949c2f5751a28814c72e3036`.

| Configuration | Full GSM8K | Evaluation time | Mean request latency | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| [TP4](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48087108138) | 1282/1319 (97.195%) | 279.43 s | 6.427 s | 261,294 |
| [TP8](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48092856102) | 1274/1319 (96.588%) | 195.28 s | 7.428 s | 251,684 |

TP4 also passed 30 kernel and 35 runtime/model tests, with one expected
NVIDIA-only skip. Both runs passed the 95% gate and completed cleanup.
The configuration uses BF16 KV, target-only decoding, Triton attention,
AITER experts and decode graphs; prefill graphs are disabled. EvalScope 1.11.1
uses four-shot prompts, greedy decoding, batch size 64 and a 16,384-token cap.

Evaluation time excludes server setup and includes evaluator work. Answers
have different lengths, so these timings do not measure fixed-length throughput
or prove that TP8 is faster than TP4. Fresh MI355X fixed-length throughput for
this PR combination remains unmeasured. The new performance CI task and unit
task rename came afterward and have local validation only.

### Checking the hardware-admission cleanup

After removing the runtime's AMD-specific capability branch, fresh MI350X
validation passed 30 kernel tests and 35 runtime/model tests, with one expected
NVIDIA-only skip. The new tests use the real loader, model constructor and
registry to check accepted and rejected hardware/provider combinations.
Simulated NVIDIA hardware in these tests checks selection; it does not execute
NVIDIA kernels.

| Configuration | Before accuracy | After accuracy | Before evaluation time | After evaluation time | Mean request time, before → after |
| --- | --- | --- | --- | --- | --- |
| TP4 | 1275/1319 (96.664%) | [1278/1319 (96.892%)](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48026969843) | 204 s | 253 s | 7.855 → 7.984 s |
| TP8 | 1280/1319 (97.043%) | [1277/1319 (96.816%)](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48028858630) | 261 s | 186 s | 6.311 → 6.218 s |

These times exclude image preparation and server startup. Both evaluations
passed the shared 95% accuracy gate and returned every answer without request
errors. The before runs are the calibration runs linked above.

GSM8K is useful for accuracy, but its answers have different lengths. Think
of a class finishing an exam: one student writing a very long answer can
delay the whole class's finish time. Here, output volume changed from 257,197
to 263,842 tokens at TP4 and from 256,116 to 251,841 at TP8. Individual long
answers changed the total duration much more than the average request time.
Those durations alone cannot establish a throughput improvement or regression.

The [fixed-length A/B run](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48031476332)
compares the old and updated runtime on the same MI350X host at TP4. Both use
EvalScope 1.11.1's `evalscope perf` client, 8,192 input tokens, exactly 1,024
output tokens, and 5,734 shared-prefix tokens (69.995%). A prefix-only warmup
precedes C8 with 64 requests and C64 with 256 requests. Random inputs use seed
42, greedy decoding and `ignore_eos=true`.

The server uses BF16 KV, Triton attention, `aiter_mxfp8` experts, 64 sequence
slots, a 512-token prefill chunk and decode graphs. Prefill graphs, host KV
storage and speculation are disabled. Both images use the same dependency
stack and offline checkpoint lookup. The only production source difference
is the hardware-admission cleanup in `mxfp8_nvfp4.py`; this comparison does
not isolate the earlier kernel or shared HIP/HSA setup changes.

| Concurrency | Before output tokens/s | After output tokens/s | Change | Before → after TTFT (ms) | Before → after TPOT (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| C8 | 445.56 | 441.34 | -0.95% | 3432.73 → 3419.99 | 14.60 → 14.78 |
| C64 | 964.72 | 960.87 | -0.40% | 23294.52 → 23498.36 | 43.42 → 43.54 |

Throughput is the total across four GPUs and includes draining the fixed
request count. Every arm completed all 64/256 requests with zero failures,
exactly 8,192/1,024 average token lengths and a client-reported 69.9951% KV
cache hit rate. Saved client commands and server YAMLs are identical between
arms; both pipeline results and container cleanup passed.

The measured throughput differences are under 1%. This single paired run
shows no large performance change, but cannot establish a repeatable small
regression or improvement. Think of timing the same delivery route twice:
nearly equal times confirm that a paperwork change did not cause a large
delay; they do not prove the vans have identical speed in every condition.

The before image is built at `3cec1b1c2fe9fde18868e040c1c8e0cfc631af0c`;
the updated runtime image is `08c0b94c69c6d3cca234937fc12d925f8736af45`.
The fork-only benchmark harness is recorded at
`80c0a4028a5f17d9756c92bc889a43aab663a252`. These MI350X decode-graph results
are separate from the earlier MI355X measurements with prefill graphs below.

### MI350X decode optimization experiment

The separate experiment branch changes the gfx950 MXFP8 decode matrix tiles
and distributes sparse-index work using the visible sequence length. Think of
the second change as dividing the books actually on a shelf among workers,
instead of dividing the shelf's maximum capacity and leaving some workers
without books. It keeps the fixed launch layout needed for graph replay.

The [decode benchmark](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48047695970)
compares source `63a7c417ebcc0f1fb26ad1d3871fc473a4fc6a20` with the
[baseline](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48003523018)
at `4b70d7fbf7cdafd72334273bfb85fa3f5b44d622`. Both use MI350X TP4, FP8 main
K/V, BF16 index keys, MXFP8 experts, PF1024, prefill/decode graphs and real
DSpark acceptance with three draft tokens. The stock EvalScope client submits
fixed 8K/1K requests for 300 seconds per concurrency, then drains them, with a
69.995% shared prefix. Server commands, client commands and image IDs match.

| Concurrency | Before output tokens/s | After output tokens/s | Observed change | Mean accepted length, before → after |
| --- | ---: | ---: | ---: | ---: |
| C8 | 1027.14 | 1141.18 | +11.10% | 2.993 → 3.107 |
| C64 | 2359.07 | 2406.16 | +2.00% | 3.102 → 3.053 |

These are totals across four GPUs. The candidate completed 339 requests at
C8 and 749 at C64, with zero failures and exact 8,192/1,024 token lengths.
The run also passed 64 kernel/model tests. Baseline files whose upload had
failed were recovered with source checks and all 113 file hashes verified.

This is one before/after measurement. In particular, the small C64 difference
needs repetition. Accepted length means output tokens per speculative verify
round, including the bonus token. Its per-point changes prevent treating the
whole throughput difference as an isolated kernel speedup. Whole-run means
were almost identical, but hid that C8 increased while C64 decreased. A test
with speculation disabled is a useful additional control; it must cover the
matrix shapes affected by the tuning, not just repeat the concurrency labels.

The combined decode source already passed full GSM8K in
[run 47999938302](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/47999938302):
1,274/1,319 strict matches (96.588%). Saved answers independently reproduce
that score. Those older lm-eval prompts differ from the standard EvalScope
qualification above. This experiment uses an earlier source/dependency stack
than the public PR qualification; its results do not update the public PR's
MI355X performance claim.

The next candidate, `minimax-amd-decode-fp8-index`, adds the separately tested
FP8 index storage to these decode changes. It needs its own TP4/TP8 serving,
full accuracy and throughput qualification. The existing support PRs remain
separate from these experiments.

## Source revisions

These long identifiers are version fingerprints, like the edition number of a
textbook. They make a result reproducible. You can skip them on a first reading.

<details>
<summary>Exact versions and PR relationships</summary>

| Item | Revision or reference |
| --- | --- |
| Audited TS source | [`8cfed308eef2b7b738581156b32760a70c677221`](https://github.com/ajith-sirra-amd/tokenspeed/commit/8cfed308eef2b7b738581156b32760a70c677221) |
| Upstream base of audited source | `0e7c82af5597d2687417cdde36f6da68c3441355` |
| Attention configuration fix | [PR #4305](https://github.com/lightseekorg/tokenspeed/pull/4305), head `69ecd7e969aad1285605bb733dc72170137d4dd0` at audit |
| AMD model support | [PR #4306](https://github.com/lightseekorg/tokenspeed/pull/4306), head `b5c7c046f0eaa3fc46a3b420b988865b758aceeb` at audit |
| Historical combined validation source | [PR #4304](https://github.com/lightseekorg/tokenspeed/pull/4304), head `8cfed308eef2b7b738581156b32760a70c677221` at audit |
| SA reference | [Run 45233004275, attempt 1](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45233004275/attempts/1), single-instance TP4 results |

At the historical revisions above, the combined validation tree contained
the focused pair applied together. It was not another independent optimization.
#4304 has since been reduced to CI only, as described above; these older
revisions identify the implementation actually exercised by the older runs.

Use the [pinned model recipe](https://github.com/ajith-sirra-amd/tokenspeed/blob/8cfed308eef2b7b738581156b32760a70c677221/docs/recipes/minimax-m3-1.md)
for installation and supported provider details. An unmodified older `main`
checkout should not be assumed to contain these support changes.

</details>

## What the AMD support adds

- A registry-selected `aiter_mxfp8` expert provider restricted to AMD gfx950.
- One-time canonical NVFP4 expert-weight conversion to MXFP8, including scale
  handling and AITER weight/scale layout preparation.
- MiniMax's generalized SwiGLU semantics: alpha 1.702, clamp 7 and up offset 1.
- Index-query head replication consistent with KV-head replication at TP8.
- Correct MHA configuration for dense leaves of the MSA attention backend.
- Numerical and serving validation for the supported path.

MI350X and MI355X share gfx950, so this provider applies to both. The selected
provider requires EP1, meaning experts are not distributed into separate expert
groups. TP4/TP8 instead splits model calculations across four/eight GPUs. Native AMD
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

These checks answer different questions: kernel tests check numerical pieces,
serving tests check the request lifecycle, and GSM8K checks answers to a math
reasoning dataset. Passing one does not replace the others.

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

## Exact SA reference command

SA image:

```text
vllm/vllm-openai-rocm:minimax-m31-flash-75bc8cf1@sha256:f8e8ab239e5edb7c3070c5802fc7fc0cbb889513bf81183dfc98ce1c77e1dfe1
```

Performance-relevant environment from the reference job:

```bash
export DEBUG_HIP_DYNAMIC_QUEUES=0
export DEBUG_HIP_IGNORE_STREAM_PRIORITY=0
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_MOE=1
export VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0
export VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_USE_V2_MODEL_RUNNER=1
```

The single-instance TP4 C64 server command, reformatted from the job log:

```bash
vllm serve amd/MiniMax-M3.1-Flash-Quark-MXFP4 \
  --served-model-name amd/MiniMax-M3.1-Flash-Quark-MXFP4 \
  --host 0.0.0.0 --port 8000 --device-ids 0,1,2,3 \
  --tensor-parallel-size 4 --moe-backend aiter \
  --kv-cache-dtype nvfp4 --block-size 128 \
  --attention-config '{"indexer_kv_dtype":"nvfp4","indexer_decode_cp":true}' \
  --compilation-config '{"max_cudagraph_capture_size":2048}' \
  --enable-dbo --dbo-decode-token-threshold 32768 \
  --dbo-prefill-token-threshold 16384 \
  --max-model-len 1048576 --max-num-batched-tokens 32768 \
  --max-num-seqs 128 --gpu-memory-utilization 0.9 \
  --enable-prefix-caching --disable-hybrid-kv-cache-manager \
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":1349000000000,"lazy_offload":false,"cpu_lru_eviction":true}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":2.88}' \
  --enable-batch-sharded-sampling --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser minimax_m3 \
  --reasoning-parser minimax_m3 --renderer-num-workers 8 \
  --language-model-only --disable-uvicorn-access-log --trust-remote-code
```

The image's logs confirm custom `amd_kernels` routes. The `aiter` backend flag
alone does not describe every selected kernel. Likewise, NVFP4 cache storage
does not imply that attention performs all arithmetic in FP4.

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
and [exact SA server command](#exact-sa-reference-command).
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


## Learning from merged model-support reviews

These examples show how reviewers assessed real changes. They are useful
precedents, not a guarantee that another PR will be accepted.

| Merged PR | What the review or validation established | Apply the lesson |
| --- | --- | --- |
| [#4069: AMD GLM checkpoint support](https://github.com/lightseekorg/tokenspeed/pull/4069) | Maintainer `antiagainst` requested explicit NVIDIA/AMD recipe sections and complete AMD parameters, then approved. Automated review checked unaffected loaders, numerical semantics, wide offsets and recompilation. | Make the supported configuration reproducible and preserve other models' behavior. |
| [#4154: AMD GLM CI](https://github.com/lightseekorg/tokenspeed/pull/4154) | A separate small CI PR used shared YAMLs and dispatcher entries. Three GSM8K scores of 0.961–0.964 supported a 0.94 threshold. Automated review checked prompt headroom and client/server concurrency. | Reuse CI infrastructure and derive the accuracy gate from measurements. |
| [#4193: Qwen4 on gfx950](https://github.com/lightseekorg/tokenspeed/pull/4193) | Reused existing kernels, reported repeated serial A/B runs and full GSM8K, and passed 931 tests with 132 skipped. Review caught test names and algorithm docs that no longer matched coverage. | Measure with controlled settings and keep contracts and coverage descriptions accurate. |
| [#3205: MiniMax shared decoder](https://github.com/lightseekorg/tokenspeed/pull/3205) | Replaced a copied forward path with `BaseDecoderLayer`. Automated review found that a test missed the positive previous-MoE case. | Use shared model structures and write tests that expose incomplete implementations. |
| [#3682: Inkling 2 Mini](https://github.com/lightseekorg/tokenspeed/pull/3682) | Automated review found a cold-cache first-start problem and rejected production fallbacks added only for incomplete test fixtures. | Check first startup; fix tests without weakening production contracts. |
| [#4147: Qwen4 NVFP4](https://github.com/lightseekorg/tokenspeed/pull/4147) | Automated review checked provider placement, unsupported settings, int64 offsets, recompilation, and allocation release/resume. | Hardware support covers selection and memory lifecycle as well as generated answers. |

Human maintainer requests and automated findings are distinguished above.
The repository's own `AGENTS.md` supplies the explicit architectural rules:
shared execution paths, third-party kernels behind `tokenspeed-kernel`,
registry dispatch, optional vendor dependencies, and behavioral tests.
A successful model run alone does not establish compliance with those rules.
