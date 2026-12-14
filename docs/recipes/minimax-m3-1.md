# MiniMax M3.1 {#minimax-m3-1}

Serve `MiniMaxAI/MiniMax-M3.1-Flash` on Blackwell with its bundled DSpark
draft, or serve the target alone on AMD MI350X/MI355X as described below.

## Prerequisites

Before you start, complete the following preparations:

- Prepare four Blackwell GPUs (GB200 or GB300) for the builder configuration,
  or four/eight AMD gfx950 GPUs for the target-only AMD configuration below.
- Install TokenSpeed, the `hf` command, and `curl`. For TokenSpeed installation
  instructions, see [Getting started](../guides/getting-started.md).
- Obtain access to the `MiniMaxAI/MiniMax-M3.1-Flash` checkpoint on Hugging
  Face.
- Make TCP port `8000` available on the server host.
- Review and trust the checkpoint's remote code. The server command passes
  `--trust-remote-code`.

For checkpoints that declare `quant_method: mxfp8` with
`moe_quant_algo: NVFP4`, TokenSpeed automatically selects `mxfp8_nvfp4`.
On Blackwell, projections use MXFP8 and routed experts use NVFP4. On AMD
gfx950, the optional `aiter_mxfp8` provider converts stored NVFP4 experts to
MXFP8 once at load time.

## Launch the server

The builder provides the Blackwell commands to download the checkpoint,
launch the server, and verify it. For AMD, use the explicit command below.

<RecipeBuilder :models="['minimax-m3-1']" />

The download command stores the local snapshot path in `model_dir`, which the
launch command reads for both the target and its bundled DSpark draft. Run both
commands in the same shell.

Run the verification request from another terminal on the server host. It
prints `200` when TokenSpeed is ready to accept requests.

## Configure DSpark widths

Set `--speculative-num-steps` to the DSpark checkpoint's `block_size`, and set
`--speculative-num-draft-tokens` to `block_size + 1`. For more information
about the width conventions, see
[Speculative decoding](../configuration/server.md#speculative-decoding).

## Optional: Serve the target without DSpark

To serve the target alone, turn off **Speculative decoding** in the builder,
which removes the `--speculative-*` options from the launch command.

## AMD MI350X / MI355X

The target-only AMD path uses MXFP8 projections/experts and BF16 KV with
`--attention-backend triton --moe-backend aiter_mxfp8`. It supports TP4 and TP8
with EP1. Expert conversion preserves separate gate/up global scales and the
BF16 rounding before MXFP8 quantization. This is not native FP4 expert execution.

Use an AITER/FlyDSL build providing `ActivationType.Swiglu`, per-1x32 MXFP8
quantization, interleaved expert layouts and `swiglu_limit`. The validated GPU
dependency base is
`vllm/vllm-openai-rocm@sha256:dcc099d8f37cbc3bbf504b88122592e82f86999789e8fb06204601faea6de487`
with TokenSpeed and its kernel packages installed from matching source. Keep
the image's Torch/AITER/FlyDSL versions together. ROCm setup builds
`torch_memory_saver==0.0.10` from source with `TMS_PLATFORM=hip`; PyPI's CUDA
wheels are not a substitute.

```bash
export AITER_FLYDSL_FORCE_REDUCE=1
model_dir=/path/to/MiniMax-M3.1-Flash

ts serve "$model_dir" \
    --tensor-parallel-size 4 \
    --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --attention-backend triton --moe-backend aiter_mxfp8 \
    --max-model-len 10240 --max-total-tokens 655360 \
    --max-num-seqs 64 --chunked-prefill-size 512 \
    --disable-prefill-graph --max-cudagraph-capture-size 64 \
    --cudagraph-capture-sizes 1 2 4 8 16 32 64 \
    --enable-prefix-caching --disable-kvstore --trust-remote-code
```

Set `--tensor-parallel-size 8` for TP8. The explicit FlyDSL reduction setting
is the tested configuration for repeatability and memory release/resume;
it avoids BF16 atomic route accumulation. Keep a writable AITER/FlyDSL cache
when serving from a read-only image. These bounds cover the fixed 8K/1K
validation workload, not a million-token context claim. AMD speculative,
multimodal and compressed-KV configurations are outside this recipe's
validation scope.

### Validation workflow

The validation workflow selects an explicit runner label and verifies the
runner name before inspecting the host or starting containers. The MI350X
validation target uses the `mi350x-02` label and an HF cache rooted at
`/data/hf_cache/hub`; pass the resolved `snapshots/<revision>` directory as
`model_path` when selecting a cached checkpoint explicitly.

The workflow's `prefill_chunk_size` input selects 512, 1024 or 2048 tokens.
The default is 512. Full-graph runs capture that same size, so changing the
chunk does not silently send the larger prefill through eager execution.
Keep checkpoint, image, TP, concurrency and client workload fixed when
comparing chunk sizes. This is scheduling/graph configuration tuning;
correctness and throughput must be measured for each selected configuration.

The validation workflow's `paths` task also enables the upstream model-CI
checks for forward-path host synchronization and JIT specialization after
startup. These checks must pass before claiming upstream CI compatibility.

The experimental `profile` task uses the native `/start_profile` endpoint
with `activities: ["CPU", "PROTON"]`, ROCm's `roctracer` backend and Chrome trace
output. The `agentic_concurrency` input sets profile concurrency. After warming
a 128K shared prefix, each request adds 1K input tokens and generates 64 tokens.
The capture is capped at 12 forwards per stage, further limited by one wave's
prefill work (8 forwards at C16 with a 2048-token chunk). Stage transitions may
end prefill capture earlier; `forward-summary.json` records actual scheduled
batches. It keeps the traces and reports
the ten largest sums of device kernel durations, separately for prefill and
decode. CPU scopes and copies are excluded; a missing rank, stage or GPU
kernel record fails the task. Summed kernel time across GPUs is not elapsed
request time or benchmark throughput. This diagnostic tests an alternative
to Torch GPU profiling; successful capture is not assumed.

#### Full GSM8K validation

The MiniMax AMD validation workflow's `accuracy` task evaluates all 1,319
GSM8K test questions with the pinned lm-evaluation-harness, five-shot prompts,
greedy decoding, and a 16,384-token output limit. The task records the dataset
revision, evaluator revision, server and client commands, all model answers,
and both strict-match and flexible-extraction scores. Each metric must reach
0.90; incomplete output or a subset cannot pass. This is a full accuracy run,
not the earlier 32-question smoke check.

The client has 64 requests in flight. Serving uses a 20,480-token context and
a 655,360-token KV pool, with the selected TP4/TP8 and execution mode. A score
is specific to those settings and the checkpoint recorded in the artifacts;
matching another server's evaluation protocol does not make its weights,
quantization, or inference configuration identical.

The validation-only `download` task can stage the pinned checkpoint in a
writable cache supplied through `model_cache`. It reuses matching-size,
content-addressed blobs from the existing read-only cache and downloads
missing files. It checks available storage before downloading and verifies
all target/draft weight indices afterwards; no GPU allocation is involved.


## Experimental Quark MXFP4 checkpoint path

The Quark MXFP4 path keeps routed expert weights and activations in MXFP4.
MiniMax generalized SwiGLU uses alpha 1.702, beta 1 and clamp 7 in the
native gfx950 gate/up stages. Standard-model activation rounding is unchanged.
The checkpoint's 1x32 E8M0 MXFP8 projection overrides use the existing MXFP8
linear method. Loading renames their scale tensors without converting values.
The five QKV/index projection components must all use the same format.
GPU kernel checks and model-level accuracy are separate qualifications; this
experimental integration does not establish serving throughput or SA parity.
