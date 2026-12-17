# MiniMax-M3.1-Flash on AMD: PRs explained simply

TokenSpeed already supported this model. Our work extends it to AMD MI350X/MI355X,
checks that it works, and improves its speed. Status checked on 17 December 2026.

| PR and status | Why was it needed? | What does it do? |
| --- | --- | --- |
| [#4305 — Attention fix](https://github.com/lightseekorg/tokenspeed/pull/4305) · **Merged** | One attention component received the wrong settings and could fail to start. | Gives it the correct settings while sharing the existing conversation cache. |
| [#4306 — AMD support](https://github.com/lightseekorg/tokenspeed/pull/4306) · **Merged** | The existing model needed GPU calculation routines for AMD. | Adds in-tree Gluon kernels, converts stored 4-bit expert weights to 8-bit for computation, and supports four or eight GPUs. |
| [#4304 — Automated checks](https://github.com/lightseekorg/tokenspeed/pull/4304) · **Open** | Future changes could break AMD accuracy or speed. | Adds full GSM8K accuracy tests and fixed-length speed checks to the standard CI system. |
| [#4803 — Faster attention lookup](https://github.com/lightseekorg/tokenspeed/pull/4803) · **Ready for review** | Finding relevant parts of a long conversation repeatedly reads a large lookup cache. | Shrinks that cache from 256 to 72 bytes per token and speeds up scoring and selection of text blocks. Storage is 4-bit; scoring still uses BF16 arithmetic. |
| [#4366 — Earlier AMD library fix](https://github.com/lightseekorg/tokenspeed/pull/4366) · **Closed, not merged** | PyTorch and the memory manager could load incompatible AMD libraries. | Proposed making both use the same libraries. Replaced by the packaging solution below. |
| [#4742 — Correct memory-manager package](https://github.com/lightseekorg/tokenspeed/pull/4742) · **Merged; upstream supporting PR** | AMD could receive a memory-manager package built for NVIDIA. | Installs the correct AMD or NVIDIA package. This replaces the need for #4366. |

For the detailed explanation, see the [model and execution guide](minimax-amd-execution-guide.md).
