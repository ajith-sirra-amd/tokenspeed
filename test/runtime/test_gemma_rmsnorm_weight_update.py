# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""A Gemma norm's fused-kernel gain follows weight loads in its own storage."""

import torch

from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm


def test_weight_load_updates_gemma_gain_in_place() -> None:
    # Graph-captured fused all-reduce + norm kernels read gemma_weight by
    # address, so a reload must change its values, not its storage.
    norm = GemmaRMSNorm(16)
    address = norm.gemma_weight.data_ptr()
    for update in (torch.linspace(-0.5, 0.5, 16), torch.full((16,), 0.25)):
        norm.weight.weight_loader(norm.weight, update)
        assert norm.gemma_weight.data_ptr() == address
        torch.testing.assert_close(norm.gemma_weight, update + 1, rtol=0, atol=0)
    assert "gemma_weight" in dict(norm.named_buffers())
