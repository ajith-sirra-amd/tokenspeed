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

from test.ci_system.minimax_amd_smoke import check_chat_answer, check_completion

import pytest


@pytest.mark.parametrize(
    "validation,backend,message",
    [
        ("agentic_paths", "invalid", "Unsupported host-cache IO"),
        ("paths", "kernel", "requires an agentic validation phase"),
    ],
)
def test_rejects_invalid_or_unused_host_cache_backend(
    tmp_path, validation, backend, message
):
    from test.ci_system.minimax_amd_smoke import run_smoke

    with pytest.raises(ValueError, match=message):
        run_smoke(
            tmp_path,
            tmp_path,
            validation=validation,
            decoding="dspark",
            execution_mode="full_graph",
            prefill_chunk_size=1024,
            benchmark_concurrencies=(8, 64),
            tp=4,
            host_cache_io=backend,
            index_cache_dtype="bfloat16",
            moe_backend="aiter_mxfp8",
            server_settings="previous",
        )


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


def chat_response(text, *, completion_tokens=3):
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": completion_tokens},
    }


@pytest.mark.parametrize(
    "text",
    ["Paris", "Paris.", '"Paris"', "<mm:think>The city is Paris.</mm:think>Paris"],
)
def test_chat_answer_accepts_the_requested_fact(text):
    assert check_chat_answer(chat_response(text), "Paris") == text


@pytest.mark.parametrize(
    "text", [None, "", "London", "Paris invoke invoke 0x00", "<mm:think>Paris"]
)
def test_chat_answer_rejects_missing_wrong_or_garbled_answers(text):
    with pytest.raises(ValueError):
        check_chat_answer(chat_response(text), "Paris")


def test_chat_answer_requires_generation_usage():
    with pytest.raises(ValueError, match="usage"):
        check_chat_answer(chat_response("Paris", completion_tokens=0), "Paris")


def test_dspark_reports_natural_acceptance():
    from test.ci_system.minimax_amd_smoke import check_dspark_metrics

    result = check_dspark_metrics(
        'tokenspeed:spec_decode_num_drafts_total{rank="0"} 10\n'
        'tokenspeed:spec_decode_num_draft_tokens_total{rank="0"} 30\n'
        'tokenspeed:spec_decode_num_accepted_tokens_total{rank="0"} 20\n',
        decoding="dspark",
        server_settings="previous",
    )
    assert result["mean_accepted_length_including_bonus"] == 3
    assert result["draft_acceptance_percent"] == pytest.approx(200 / 3)
    assert result["synthetic_acceptance"] is False


@pytest.mark.parametrize("rounds,drafted,accepted", [(0, 0, 0), (1, 0, 0), (1, 3, 4)])
def test_dspark_rejects_inactive_or_inconsistent_counters(rounds, drafted, accepted):
    from test.ci_system.minimax_amd_smoke import check_dspark_metrics

    metrics = (
        f"tokenspeed:spec_decode_num_drafts_total {rounds}\n"
        f"tokenspeed:spec_decode_num_draft_tokens_total {drafted}\n"
        f"tokenspeed:spec_decode_num_accepted_tokens_total {accepted}\n"
    )
    with pytest.raises(ValueError, match="DSpark"):
        check_dspark_metrics(metrics, decoding="dspark", server_settings="previous")


def test_dspark_keeps_zero_acceptance_visible():
    from test.ci_system.minimax_amd_smoke import check_dspark_metrics

    result = check_dspark_metrics(
        "tokenspeed:spec_decode_num_drafts_total 10\n"
        "tokenspeed:spec_decode_num_draft_tokens_total 30\n"
        "tokenspeed:spec_decode_num_accepted_tokens_total 0\n",
        decoding="dspark",
        server_settings="previous",
    )
    assert result["draft_acceptance_percent"] == 0
    assert result["mean_accepted_length_including_bonus"] == 1


def test_sa_synthetic_mode_is_explicit_and_labeled(tmp_path):
    from test.ci_system.minimax_amd_smoke import check_dspark_metrics, decoding_args

    (tmp_path / "dspark").mkdir()
    (tmp_path / "dspark/config.json").write_text("{}")
    args = decoding_args(tmp_path, decoding="dspark_sa", server_settings="previous")
    assert args[args.index("--sampling-backend") + 1] == "triton"
    assert args[args.index("--synthetic-acceptance-length") + 1] == "2.88"
    assert "--enable-speculative-sampling" in args
    real = decoding_args(tmp_path, decoding="dspark", server_settings="previous")
    assert "--synthetic-acceptance-length" not in real
    result = check_dspark_metrics(
        "tokenspeed:spec_decode_num_drafts_total 100\n"
        "tokenspeed:spec_decode_num_draft_tokens_total 300\n"
        "tokenspeed:spec_decode_num_accepted_tokens_total 188\n",
        decoding="dspark_sa",
        server_settings="previous",
    )
    assert result["synthetic_acceptance"] is True
    assert result["mean_accepted_length_including_bonus"] == pytest.approx(2.88)
    assert result["draft_sample_method"] == "probabilistic"


@pytest.mark.parametrize(
    "validation", ["accuracy", "paths", "agentic_paths", "long_context", "smoke"]
)
def test_sa_synthetic_cannot_qualify_accuracy(tmp_path, validation):
    from test.ci_system.minimax_amd_smoke import run_smoke

    with pytest.raises(ValueError, match="benchmark-only"):
        run_smoke(
            tmp_path,
            tmp_path,
            validation=validation,
            decoding="dspark_sa",
            execution_mode="full_graph",
            prefill_chunk_size=2048,
            benchmark_concurrencies=(16,),
            tp=4,
            host_cache_io="direct",
            index_cache_dtype="bfloat16",
            moe_backend="aiter_mxfp8",
            server_settings="previous",
        )


@pytest.mark.parametrize("validation", ["agentic", "profile", "benchmark"])
def test_sa_c16_separates_prefill_budget_from_graph_capture(validation):
    from test.ci_system.minimax_amd_smoke import execution_args, scheduling_args

    flags, capacity, graph_limit = scheduling_args(
        validation=validation, prefill_chunk_size=32768, server_settings="sa_c16"
    )
    options = dict(zip(flags[::2], flags[1::2]))
    assert options["--chunked-prefill-size"] == "32768"
    assert options["--max-prefill-tokens"] == "32768"
    assert options["--max-num-seqs"] == "32"
    assert options["--gpu-memory-utilization"] == "0.85"
    assert "--max-total-tokens" not in options
    graphs = execution_args(
        "full_graph", prefill_graph_max_tokens=graph_limit, max_sequences=capacity
    )
    assert graphs[graphs.index("--prefill-graph-max-tokens") + 1] == "2048"
    assert graphs[graphs.index("--prefill-graph-capture-token-sizes") + 1] == "2048"
    assert graphs[graphs.index("--max-cudagraph-capture-size") + 1] == "32"


@pytest.mark.parametrize(
    "validation,chunk", [("accuracy", 32768), ("agentic", 2048), ("benchmark", 2048)]
)
def test_sa_c16_rejects_conflicting_workload_or_prefill(validation, chunk):
    from test.ci_system.minimax_amd_smoke import scheduling_args

    with pytest.raises(ValueError, match="SA C16 settings require"):
        scheduling_args(
            validation=validation, prefill_chunk_size=chunk, server_settings="sa_c16"
        )


def test_sa_c16_matches_seven_proposals_and_golden_acceptance(tmp_path):
    from test.ci_system.minimax_amd_smoke import check_dspark_metrics, decoding_args

    (tmp_path / "dspark").mkdir()
    (tmp_path / "dspark/config.json").write_text("{}")
    flags = decoding_args(tmp_path, decoding="dspark_sa", server_settings="sa_c16")
    assert flags[flags.index("--speculative-num-steps") + 1] == "7"
    # TS includes the target bonus token in this flag; SA counts proposals only.
    assert flags[flags.index("--speculative-num-draft-tokens") + 1] == "8"
    assert flags[flags.index("--synthetic-acceptance-length") + 1] == "4.04"
    report = check_dspark_metrics(
        "tokenspeed:spec_decode_num_drafts_total 100\n"
        "tokenspeed:spec_decode_num_draft_tokens_total 700\n"
        "tokenspeed:spec_decode_num_accepted_tokens_total 304\n",
        decoding="dspark_sa",
        server_settings="sa_c16",
    )
    assert report["configured_draft_tokens"] == 7
    assert report["configured_acceptance_length"] == 4.04
    assert report["mean_accepted_length_including_bonus"] == pytest.approx(4.04)


def test_previous_agentic_settings_stay_available():
    from test.ci_system.minimax_amd_smoke import scheduling_args

    flags, capacity, graph_limit = scheduling_args(
        validation="agentic", prefill_chunk_size=2048, server_settings="previous"
    )
    options = dict(zip(flags[::2], flags[1::2]))
    assert options["--max-total-tokens"] == "2097152"
    assert options["--max-num-seqs"] == "128"
    assert capacity == 128
    assert graph_limit == 2048
