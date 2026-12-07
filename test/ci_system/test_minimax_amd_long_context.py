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

"""Exercise exact prompt placement and retrieval-result validation."""

from test.ci_system.minimax_amd_long_context import assemble_prompt, check_retrieval

import pytest


@pytest.mark.parametrize("size", [11, 32768, 131072, 262144])
@pytest.mark.parametrize("fraction", [0, 0.1, 0.5, 0.9, 1])
def test_prompt_budget_and_needle_placement(size, fraction):
    prompt = assemble_prompt(
        [1, 2], [3, 4, 5], [7, 8], [9], total_tokens=size, needle_fraction=fraction
    )
    assert len(prompt) == size
    assert prompt[:2] == [1, 2] and prompt[-1] == 9
    offset = 2 + int((size - 5) * fraction)
    assert prompt[offset : offset + 2] == [7, 8]
    assert prompt.count(7) == 1


@pytest.mark.parametrize(
    "size,filler,fraction", [(2, [3], 0.5), (8, [], 0.5), (8, [3], -0.1), (8, [3], 1.1)]
)
def test_invalid_prompt_is_rejected(size, filler, fraction):
    with pytest.raises(ValueError):
        assemble_prompt(
            [1], filler, [2], [4], total_tokens=size, needle_fraction=fraction
        )


def response(text, prompt=131072, completion=12):
    return {
        "choices": [{"text": text}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion},
    }


def test_retrieval_checks_final_answer_after_reasoning():
    value = check_retrieval(
        response("<mm:think>Ignore 11111111.</mm:think>73421986"),
        expected="73421986",
        prompt_tokens=131072,
    )
    assert value["answer"] == "73421986"


@pytest.mark.parametrize(
    "text",
    [
        "wrong",
        "173421986",
        "734219860",
        "73421986 or 11111111",
        "<mm:think>73421986</mm:think>I do not know",
    ],
)
def test_incorrect_or_ambiguous_retrieval_is_rejected(text):
    with pytest.raises(ValueError, match="retrieval failed"):
        check_retrieval(response(text), expected="73421986", prompt_tokens=131072)


@pytest.mark.parametrize("prompt,completion", [(8192, 12), (131072, 0), (131072, 257)])
def test_truncated_input_or_wrong_output_budget_is_rejected(prompt, completion):
    with pytest.raises(ValueError, match="token budget"):
        check_retrieval(
            response("73421986", prompt, completion),
            expected="73421986",
            prompt_tokens=131072,
        )
