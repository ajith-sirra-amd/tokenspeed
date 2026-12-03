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

"""Reject empty or non-generating server responses in the MiniMax smoke check."""

from test.ci_system.minimax_amd_smoke import check_completion

import pytest


def response(text, prompt_tokens, completion_tokens):
    return {
        "choices": [{"text": text}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
    }


def test_generated_text_and_usage_are_retained():
    assert check_completion(response("Paris.", 5, 2)) == "Paris."


@pytest.mark.parametrize(
    "text,prompt_tokens,completion_tokens",
    [
        ("", 5, 1),
        ("   ", 5, 1),
        (None, 5, 1),
        ("Paris.", 0, 2),
        ("Paris.", 5, 0),
    ],
)
def test_non_generating_response_fails(text, prompt_tokens, completion_tokens):
    with pytest.raises(ValueError):
        check_completion(response(text, prompt_tokens, completion_tokens))
