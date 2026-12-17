# MiniMax-M3.1-Flash on AMD: PRs explained simply

TokenSpeed already supported this model. Our work extends it to AMD MI350X/MI355X,
checks that it works, and improves its speed. Status checked on 17 December 2026.

| PR and status | Why was it needed? | What does it do? |
| --- | --- | --- |
| [#4305 — Attention fix](https://github.com/lightseekorg/tokenspeed/pull/4305) · **Merged** | One attention component received the wrong settings and could fail to start. | Gives it the correct settings while sharing the existing conversation cache. |
| [#4306 — AMD support](https://github.com/lightseekorg/tokenspeed/pull/4306) · **Merged** | The existing model needed GPU calculation routines for AMD. | Adds in-tree Gluon kernels, converts stored 4-bit expert weights to 8-bit for computation, and supports four or eight GPUs. |
| [#4304 — Automated checks](https://github.com/lightseekorg/tokenspeed/pull/4304) · **Open** | Future changes could break AMD accuracy or speed. | Adds full GSM8K accuracy tests and fixed-length speed checks to the standard CI system. |
| [#4803 — Faster attention lookup](https://github.com/lightseekorg/tokenspeed/pull/4803) · **Ready for review** | Finding relevant parts of a long conversation repeatedly reads a large lookup cache. | Shrinks that cache from 256 to 72 bytes per token and speeds up scoring and selection of text blocks. Storage is 4-bit; scoring still uses BF16 arithmetic. |

## #4305: give the attention component the right instructions

**Attention** decides which earlier words help produce the next word. MiniMax
uses both dense and sparse attention operations. Its dense component expects
ordinary multi-head attention settings (`MHAConfig`), but was receiving the
hybrid attention configuration (`MSAConfig`). That mismatch could break setup.

The fix supplies the right head sizes and computation backend while preserving
the shared cache. Think of two workers sharing one filing cabinet: each needs
the right instructions, but neither needs a second cabinet.

## #4306: connect the existing model to AMD GPU routines

MiniMax is a **mixture-of-experts** model: a router chooses a few specialised
calculation blocks, called experts, for each token. Their outputs are then
combined using the router's weights.

This PR supplies the AMD routines for those calculations:

- **Load:** convert the experts' stored 4-bit weights (`NVFP4`) into an 8-bit
  computation format (`MXFP8`) once when loading the model. Preserve the intended
  scaling and rounding rules.
- **Calculate:** run expert matrix multiplications and the gated activation
  (`SwiGLU`). The gate controls which calculated values pass through; the clamp
  limits extreme values. Combine expert outputs using 32-bit accumulation.
- **Connect:** register the Gluon routines inside TokenSpeed's kernel system,
  which chooses the appropriate implementation for the GPU.
- **Split across GPUs:** correct the attention/indexer head layout for eight-GPU
  execution. **TP4/TP8** means splitting model calculations across four/eight GPUs.

A **kernel** is a GPU calculation routine; **Gluon** is the tool used to write it.
These routines live inside TokenSpeed and reuse the existing model architecture.
Expert weights are stored in FP4, but their matrix products use MXFP8.

## #4304: check that future changes preserve accuracy and speed

**CI** means automated checks run by the project. This PR adds MiniMax AMD test
configurations to TokenSpeed's existing test system:

- **Accuracy:** answer all 1,319 GSM8K maths questions using four and eight GPUs.
  Require at least 95% correct answers.
- **Speed:** use four GPUs with 8,192 input tokens and 1,024 output tokens, at
  8 and 64 simultaneous requests. About 70% of the input is a shared prefix,
  allowing the server to reuse earlier calculations.
- **Regression gate:** check both output tokens/second/GPU and decoding speed
  per user. Flag a result below 95% of its recorded reference speed.

These tasks run after merge or when requested. Existing unit-test suites cover
the model and GPU routines. This PR adds checks, rather than speeding up inference.

## #4803: make the attention lookup cache smaller and faster to read

Before sparse attention reads selected conversation blocks, an **indexer** scores
blocks to find useful ones. Think of a book's index: finding the right pages should
be cheaper than reading the whole book.

The indexer stores a 128-value key for each token. This PR compresses those keys:

- **Before:** 128 values × 2 bytes (BF16) = **256 bytes per token**.
- **After:** 128 values × half a byte (FP4) + 8 scale bytes = **72 bytes per token**.
- **Saving:** about **72% less storage for this lookup cache**. This percentage
  does not describe the whole model or its main attention cache.

A scale is a multiplier that restores the range of the compact numbers. The GPU
expands packed keys into BF16 values in registers to compute match scores,
without expanding the entire cache into a large memory buffer.

An AMD Gluon scorer handles decoding. During prompt processing, independent key
blocks are scored in parallel instead of scanned in one long serial loop.
Packing and writing new keys also happen together in one kernel launch. These
changes reduce memory traffic and expose more parallel work to the GPU.

Enable it with `--msa-index-cache-dtype nvfp4`. It uses **FP4 storage with BF16
scoring arithmetic**. Full-model accuracy is checked because compressing values
can change which blocks are selected.

For more detail, see the [model and execution guide](minimax-amd-execution-guide.md)
and the linked PRs above.
