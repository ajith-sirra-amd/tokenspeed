# Four PRs that enable MiniMax on AMD

TokenSpeed already had a MiniMax model implementation. These PRs connect that
implementation to AMD MI350X/MI355X GPUs, fix two supporting problems, and add
automated checks. **TP4 means splitting the model across four GPUs; TP8 means
using eight.**

## [#4304 — Add automated AMD tests](https://github.com/lightseekorg/tokenspeed/pull/4304)

**Before:** TokenSpeed had a shared testing system and NVIDIA MiniMax test
configurations, but lacked these MiniMax AMD checks.

**What we added:** AMD kernel/model tests, a full GSM8K accuracy test and a
TP4 speed check using the existing testing system. GSM8K is a set of
**1,319 maths questions**. The accuracy test covers TP4 and TP8 and requires
at least **95%** correct answers. The speed check uses fixed 8K input/1K output
at 8 and 64 concurrent requests, with about 70% shared-prefix reuse. It flags
speed below 90% of the initial MI350X reference. Unit tests run on code changes;
accuracy and speed checks run after merge or when explicitly requested.

**Why it helps:** Future changes can be checked for broken AMD support.
Think of this PR as the inspection checklist for the other changes.
The speed gate and conventional `ut-runtime-*` task name are new CI wiring:
local checks passed, but they have not had a fresh GPU run yet.

## [#4305 — Give attention components the right settings](https://github.com/lightseekorg/tokenspeed/pull/4305)

**Before:** MiniMax combines sparse and dense attention components to read
the conversation. A dense component received sparse-attention settings,
which could make its setup fail.

**What we changed:** Give the dense component the settings it expects,
while keeping both components connected to the same existing memory cache.

**Why it helps:** Attention can initialise correctly. It is like giving a
machine attachment its correct instruction sheet. The shared storage stays
the same; this fix does not allocate a second cache.

## [#4306 — Make the existing MiniMax model run on AMD](https://github.com/lightseekorg/tokenspeed/pull/4306)

**Before:** This mixed-precision checkpoint used a path that required NVIDIA
Blackwell. The AMD expert-computation path was missing, and the model rejected
a layout needed when running across eight GPUs.

**What we added:**

- Convert the experts' stored 4-bit weights into an 8-bit format once during
  loading, so AMD kernels can use them. Experts are specialised calculation
  blocks inside the model.
- Connect AMD's AITER/FlyDSL calculation libraries through TokenSpeed's
  existing kernel-selection system.
- Correct the attention layout handling for TP8 and add AMD launch recipes
  and regression tests.

**Why it helps:** MiniMax can generate text on MI350X and MI355X using four
or eight GPUs. The existing model structure and execution system are reused.

## [#4366 — Make AMD runtime libraries agree](https://github.com/lightseekorg/tokenspeed/pull/4366)

**Before:** PyTorch and TokenSpeed's GPU-memory manager could load different
copies of the HIP/HSA libraries that communicate with AMD GPUs. This caused
failures when releasing and restoring model memory.

**What we changed:** Build the memory manager for AMD and make it use the same
HIP/HSA library files as PyTorch. Apply the setup through shared AMD CI and
the standard AMD Dockerfile.

**Why it helps:** Both components use a consistent GPU runtime. Think of two
workers following the same version of a manual. This is a general AMD setup
fix, useful beyond MiniMax.

## What has been demonstrated?

With the support and setup changes combined, MI355X passed full GSM8K at
[**97.19% with TP4**](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48087108138)
and [**96.59% with TP8**](https://github.com/ajith-sirra-amd/tokenspeed/actions/runs/48092856102).
The TP4 run also passed **65 kernel/runtime tests**. These results cover text
generation with BF16 conversation-cache storage and ordinary decoding.
They validate the combined changes; they do not measure each PR's individual
speed benefit.

For more detail: [model and execution guide](minimax-amd-execution-guide.md),
[vLLM versus TokenSpeed](minimax-vllm-vs-tokenspeed.md), and
[validation records](minimax-amd-bringup.md).
