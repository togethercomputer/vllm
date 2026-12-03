# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stop strings do not match inside an exempt (reasoning) block."""

import pytest

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import (
    STOP_EXEMPT_SPAN_KEY,
    BaseIncrementalDetokenizer,
    check_stop_strings,
)

START = "<|channel>"
END = "<channel|>"
SPAN = [START, END]


class _CharDetokenizer(BaseIncrementalDetokenizer):
    """One token id per character."""

    def decode_next(self, next_token_id: int) -> str:
        return chr(next_token_id)


def _detokenizer(
    stop,
    span=SPAN,
    include_stop_str_in_output: bool = False,
    min_tokens: int = 0,
) -> _CharDetokenizer:
    params = SamplingParams(
        stop=stop,
        include_stop_str_in_output=include_stop_str_in_output,
        min_tokens=min_tokens,
        max_tokens=1000,
        extra_args=None if span is None else {STOP_EXEMPT_SPAN_KEY: span},
    )
    request = EngineCoreRequest(
        request_id="test",
        prompt_token_ids=[],
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    return _CharDetokenizer(request)


def _run(detok: _CharDetokenizer, text: str, chunk: int):
    """Feed text in updates of `chunk` characters, the way the engine does,
    streaming deltas on the way. Returns (matched stop, final text, streamed
    text)."""
    streamed = ""
    matched = None
    for i in range(0, len(text), chunk):
        matched = detok.update([ord(c) for c in text[i : i + chunk]], False)
        if matched is not None:
            break
        streamed += detok.get_next_output_text(finished=False, delta=True)
    streamed += detok.get_next_output_text(finished=True, delta=True)
    return matched, detok.output_text, streamed


CHUNKS = [1, 2, 3, 7, 1000]


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("include", [False, True])
def test_stop_in_reasoning_is_skipped_and_matches_in_answer(chunk, include):
    text = f"{START}thought\nfirst END then more{END}The answer END tail"
    matched, out, streamed = _run(
        _detokenizer(["END"], include_stop_str_in_output=include), text, chunk
    )
    assert matched == "END"
    expected = f"{START}thought\nfirst END then more{END}The answer "
    assert out == expected + ("END" if include else "")
    assert streamed == out


@pytest.mark.parametrize("chunk", CHUNKS)
def test_without_span_stop_matches_in_reasoning(chunk):
    text = f"{START}thought\nfirst END then more{END}The answer END tail"
    matched, out, streamed = _run(_detokenizer(["END"], span=None), text, chunk)
    assert matched == "END"
    assert out == f"{START}thought\nfirst "
    assert streamed == out


@pytest.mark.parametrize("chunk", CHUNKS)
def test_no_stop_outside_reasoning_runs_to_the_end(chunk):
    text = f"{START}thought\nEND END{END}The answer"
    matched, out, streamed = _run(_detokenizer(["END"]), text, chunk)
    assert matched is None
    assert out == text
    assert streamed == text


@pytest.mark.parametrize("chunk", CHUNKS)
def test_stop_before_and_between_blocks_matches(chunk):
    # Visible text before the first block.
    matched, out, _ = _run(
        _detokenizer(["END"]), f"Hi END{START}thought\nx{END}y", chunk
    )
    assert (matched, out) == ("END", "Hi ")
    # Visible text between two blocks; both blocks are exempt.
    text = f"{START}thought\nEND{END}mid{START}thought\nEND again{END}done END."
    matched, out, streamed = _run(_detokenizer(["END"]), text, chunk)
    assert matched == "END"
    assert out == f"{START}thought\nEND{END}mid{START}thought\nEND again{END}done "
    assert streamed == out


@pytest.mark.parametrize("chunk", CHUNKS)
def test_unclosed_block_is_exempt_to_the_end(chunk):
    text = f"{START}thought\nnever closed END and on"
    matched, out, _ = _run(_detokenizer(["END"]), text, chunk)
    assert matched is None
    assert out == text


@pytest.mark.parametrize("chunk", CHUNKS)
def test_no_markers_keeps_plain_stop_behaviour(chunk):
    for span in (SPAN, None):
        matched, out, streamed = _run(
            _detokenizer(["END"], span=span), "The answer END tail", chunk
        )
        assert (matched, out, streamed) == ("END", "The answer ", "The answer ")


@pytest.mark.parametrize("chunk", CHUNKS)
def test_several_stop_strings(chunk):
    text = f"{START}thought\nAAA BBB{END}x BBB y AAA"
    matched, out, _ = _run(_detokenizer(["AAA", "BBB"]), text, chunk)
    assert matched in ("AAA", "BBB")
    # Whatever matched, it matched in the answer, never in the thinking.
    assert out.startswith(f"{START}thought\nAAA BBB{END}x ")


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("stop", [[END], [START], ["more" + END], ["x", END + "The"]])
def test_stop_string_containing_a_marker_disables_the_exemption(chunk, stop):
    text = f"{START}thought\nfirst x then more{END}The answer"
    with_span = _run(_detokenizer(stop), text, chunk)
    without_span = _run(_detokenizer(stop, span=None), text, chunk)
    assert with_span == without_span
    assert with_span[0] is not None


@pytest.mark.parametrize(
    "span", ["off", "", 0, [START], [START, END, END], [START, ""], [START, 5], {}]
)
def test_invalid_span_value_keeps_plain_stop_behaviour(span):
    detok = _detokenizer(["END"], span=span)
    assert detok.stop_exempt_span is None
    matched, out, _ = _run(detok, f"{START}thought\nfirst END{END}answer", 3)
    assert (matched, out) == ("END", f"{START}thought\nfirst ")


def test_span_without_stop_strings_is_inactive():
    detok = _detokenizer(None)
    assert detok.stop_exempt_span is None
    assert detok.stop_buffer_length == 0


@pytest.mark.parametrize("chunk", CHUNKS)
def test_min_tokens_still_respected(chunk):
    text = f"END {START}thought\nEND{END} END padding padding END tail"
    in_answer = text.index(" END padding") + 1
    last = text.index("END tail")
    assert (in_answer, last) == (36, 56)
    # Under min_tokens nothing is searched; the block is exempt as well.
    # min_tokens=10: the leading END is skipped, the one in the block is
    # exempt, the first one in the answer matches.
    matched, out, _ = _run(_detokenizer(["END"], min_tokens=10), text, chunk)
    assert (matched, out) == ("END", text[:in_answer])
    # min_tokens=45 also covers the first END in the answer.
    matched, out, _ = _run(_detokenizer(["END"], min_tokens=45), text, chunk)
    assert (matched, out) == ("END", text[:last])


def test_check_stop_strings_default_argument_is_unchanged():
    text = f"{START}a END{END}b END"
    assert check_stop_strings(text, len(text), ["END"], False) == (
        "END",
        len(START) + 2,
    )
    assert check_stop_strings(text, len(text), ["END"], False, (START, END)) == (
        "END",
        len(text) - 3,
    )
    assert check_stop_strings(text, len(text), ["END"], True, (START, END)) == (
        "END",
        -1,
    )
