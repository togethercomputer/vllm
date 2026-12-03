# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.reasoning.utils import run_reasoning_extraction, stop_holdback_deltas
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.reasoning import ReasoningParser, ReasoningParserManager

# Using mistral tokenizer as a generic mock since the actual model is not on HF
from vllm.tokenizers.registry import get_tokenizer

parser_name = "gemma4"


@pytest.fixture(scope="module")
def generic_tokenizer():
    return get_tokenizer("google/gemma-4-E2B-it")


INVALID_SIMPLE_NONSTREAMING = {
    "output": "This is a reasoning section<channel|>This is the rest",
    "reasoning": "This is a reasoning section",
    "content": "This is the rest",
    "is_reasoning_end": True,
}
INVALID_SIMPLE_STREAMING = {
    "output": "This is a reasoning section<channel|>This is the rest",
    "reasoning": None,
    "content": "This is a reasoning sectionThis is the rest",
    "is_reasoning_end": True,
}
INVALID_COMPLETE_NONSTREAMING = {
    "output": "This is a reasoning section<channel|>",
    "reasoning": "This is a reasoning section",
    "content": None,
    "is_reasoning_end": True,
}
INVALID_COMPLETE_STREAMING = {
    "output": "This is a reasoning section<channel|>",
    "reasoning": None,
    "content": "This is a reasoning section",
    "is_reasoning_end": True,
}
NO_CONTENT = {
    "output": "<|channel>This is reasoning",
    "reasoning": "This is reasoning",
    "content": None,
    "is_reasoning_end": False,
}
NO_REASONING = {
    "output": "This is content",
    "reasoning": None,
    "content": "This is content",
    "is_reasoning_end": False,
}
REASONING_WITH_CHANNEL = {
    "output": "<|channel>This is a reasoning section<channel|>This is the rest",
    "reasoning": "This is a reasoning section",
    "content": "This is the rest",
    "is_reasoning_end": True,
}
COMPLETE_REASONING_WITH_CHANNEL = {
    "output": "<|channel>This is a reasoning section<channel|>",
    "reasoning": "This is a reasoning section",
    "content": None,
    "is_reasoning_end": True,
}
MULTIPLE_LINES_WITH_CHANNEL = {
    "output": "<|channel>This\nThat<channel|>This is the rest\nThat",
    "reasoning": "This\nThat",
    "content": "This is the rest\nThat",
    "is_reasoning_end": True,
}
CHANNEL_NO_END = {
    "output": "<|channel>This is a reasoning section",
    "reasoning": "This is a reasoning section",
    "content": None,
    "is_reasoning_end": False,
}
EMPTY = {
    "output": "",
    "reasoning": None,
    "content": "",
    "is_reasoning_end": False,
}
NEW_LINE_NONSTREAMING = {
    "output": (
        "Before\n<|channel>This is a reasoning section<channel|>\nThis is the rest"
    ),
    "reasoning": "This is a reasoning section",
    "content": "\nThis is the rest",
    "is_reasoning_end": True,
}
NEW_LINE_STREAMING = {
    "output": (
        "Before\n<|channel>This is a reasoning section<channel|>\nThis is the rest"
    ),
    "reasoning": "This is a reasoning section",
    "content": "Before\n\nThis is the rest",
    "is_reasoning_end": True,
}

THOUGHT_PREFIX = {
    "output": "<|channel>thought\nActual reasoning here<channel|>Final answer",
    "reasoning": "Actual reasoning here",
    "content": "Final answer",
    "is_reasoning_end": True,
}
THOUGHT_PREFIX_ONLY = {
    "output": "<|channel>thought\n<channel|>",
    "reasoning": "",
    "content": None,
    "is_reasoning_end": True,
}
THOUGHT_PREFIX_MULTILINE = {
    "output": "<|channel>thought\nLine1\nLine2<channel|>Answer",
    "reasoning": "Line1\nLine2",
    "content": "Answer",
    "is_reasoning_end": True,
}
# "thousand" starts like "thought" but diverges — exercises Case 2→3 in streaming.
THOUGHT_PREFIX_DIVERGE = {
    "output": "<|channel>thousand reasons<channel|>Done",
    "reasoning": "thousand reasons",
    "content": "Done",
    "is_reasoning_end": True,
}
# The model isn't reasoning if we're generating tool calls.
TOOL_CALL_STARTED = {
    "output": "<|tool_call>",
    "reasoning": None,
    "content": "<|tool_call>",
    "is_reasoning_end": True,
}

TEST_CASES = [
    pytest.param(False, INVALID_SIMPLE_NONSTREAMING, id="invalid_simple"),
    pytest.param(True, INVALID_SIMPLE_STREAMING, id="invalid_simple_streaming"),
    pytest.param(False, INVALID_COMPLETE_NONSTREAMING, id="invalid_complete"),
    pytest.param(True, INVALID_COMPLETE_STREAMING, id="invalid_complete_streaming"),
    pytest.param(False, NO_CONTENT, id="no_content"),
    pytest.param(False, NO_REASONING, id="no_reasoning"),
    pytest.param(False, REASONING_WITH_CHANNEL, id="reasoning"),
    pytest.param(True, REASONING_WITH_CHANNEL, id="reasoning_streaming"),
    pytest.param(False, COMPLETE_REASONING_WITH_CHANNEL, id="complete_reasoning"),
    pytest.param(
        True, COMPLETE_REASONING_WITH_CHANNEL, id="complete_reasoning_streaming"
    ),
    pytest.param(False, MULTIPLE_LINES_WITH_CHANNEL, id="multiple_lines"),
    pytest.param(True, MULTIPLE_LINES_WITH_CHANNEL, id="multiple_lines_streaming"),
    pytest.param(False, CHANNEL_NO_END, id="no_end"),
    pytest.param(True, CHANNEL_NO_END, id="no_end_streaming"),
    pytest.param(False, EMPTY, id="empty"),
    pytest.param(False, NEW_LINE_NONSTREAMING, id="new_line"),
    pytest.param(True, NEW_LINE_STREAMING, id="new_line_streaming"),
    pytest.param(False, THOUGHT_PREFIX, id="thought_prefix"),
    pytest.param(True, THOUGHT_PREFIX, id="thought_prefix_streaming"),
    pytest.param(False, THOUGHT_PREFIX_ONLY, id="thought_prefix_only"),
    pytest.param(True, THOUGHT_PREFIX_ONLY, id="thought_prefix_only_streaming"),
    pytest.param(False, THOUGHT_PREFIX_MULTILINE, id="thought_prefix_multiline"),
    pytest.param(
        True, THOUGHT_PREFIX_MULTILINE, id="thought_prefix_multiline_streaming"
    ),
    pytest.param(False, THOUGHT_PREFIX_DIVERGE, id="thought_prefix_diverge"),
    pytest.param(True, THOUGHT_PREFIX_DIVERGE, id="thought_prefix_diverge_streaming"),
    pytest.param(False, TOOL_CALL_STARTED, id="tool_call_started"),
    pytest.param(True, TOOL_CALL_STARTED, id="tool_call_started_streaming"),
]


def gemma4_encode_output(generic_tokenizer, output: str) -> list[int]:
    # Resolve token IDs dynamically from the real tokenizer
    vocab = generic_tokenizer.get_vocab()
    start_token_id = vocab["<|channel>"]
    end_token_id = vocab["<channel|>"]

    index_start = output.find("<|channel>")
    len_start = len("<|channel>")
    index_end = output.find("<channel|>")
    len_end = len("<channel|>")

    output_tokens = []

    def _encode(text: str) -> list[int]:
        if not text:
            return []
        # Handle both raw transformers and vLLM wrappers
        enc = getattr(generic_tokenizer, "tokenizer", generic_tokenizer)
        try:
            return enc.encode(text, add_special_tokens=False)
        except TypeError:
            return enc.encode(text)

    if index_start != -1:
        output_before = output[:index_start]
        output_tokens += _encode(output_before)
        output_tokens += [start_token_id]

        if index_end != -1:
            output_middle = output[index_start + len_start : index_end]
            output_after = output[index_end + len_end :]
            output_tokens += _encode(output_middle)
            output_tokens += [end_token_id]
            output_tokens += _encode(output_after)
        else:
            output_middle = output[index_start + len_start :]
            output_tokens += _encode(output_middle)
    elif index_end != -1:
        output_before = output[:index_end]
        output_after = output[index_end + len_end :]
        output_tokens += _encode(output_before)
        output_tokens += [end_token_id]
        output_tokens += _encode(output_after)
    else:
        output_tokens += _encode(output)

    return output_tokens


@pytest.mark.parametrize("streaming, param_dict", TEST_CASES)
def test_gemma4_reasoning(
    streaming: bool,
    param_dict: dict,
    generic_tokenizer,
):
    output = param_dict["output"]
    output_tokens = gemma4_encode_output(generic_tokenizer, output)

    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        generic_tokenizer
    )

    # We use the generic run_reasoning_extraction from utils
    # Use decode per token to get standard spaces instead of
    # SentencePiece space characters
    output_token_strings = [generic_tokenizer.decode([t]) for t in output_tokens]
    reasoning, content = run_reasoning_extraction(
        parser, output_token_strings, streaming=streaming
    )

    assert reasoning == param_dict["reasoning"]
    assert content == param_dict["content"]

    # Test is_reasoning_end
    is_reasoning_end = parser.is_reasoning_end(output_tokens)
    assert is_reasoning_end == param_dict["is_reasoning_end"]


def test_gemma4_adjust_request(generic_tokenizer):
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        generic_tokenizer
    )

    request = ChatCompletionRequest(messages=[], model="test-model")
    assert request.skip_special_tokens is True

    result = parser.adjust_request(request)
    assert result.skip_special_tokens is False
    assert result is request


def test_gemma4_previous_turn_reasoning_is_reasoning_end(generic_tokenizer):
    output = (
        "<|channel>thought\n1st thought<channel|>1st content<turn|>\n"
        "<|turn>user\nThanks<|turn>model\n"
    )
    output_tokens = gemma4_encode_output(generic_tokenizer, output)
    parser: ReasoningParser = ReasoningParserManager.get_reasoning_parser(parser_name)(
        generic_tokenizer
    )
    is_reasoning_end = parser.is_reasoning_end(output_tokens)
    assert not is_reasoning_end


# ---------------------------------------------------------------------------
# Markers split across deltas by the detokenizer's stop-string holdback
# ---------------------------------------------------------------------------


def _stream(parser: ReasoningParser, deltas: list[str]) -> tuple[str, str]:
    """Stream ``deltas`` and flush at the end, as the serving layer does."""
    msgs = [parser.extract_reasoning_streaming("", "", d, [], [], []) for d in deltas]
    msgs.append(parser.flush_reasoning_streaming())
    reasoning = "".join(m.reasoning or "" for m in msgs if m is not None)
    content = "".join(m.content or "" for m in msgs if m is not None)
    return reasoning, content


SPLIT_MARKER_CASES = [
    pytest.param(
        ["<|channel>", "thought", "\n", "The", " user", " asks", ".", "<channel|>"]
        + ["Paris"],
        "The user asks.",
        "Paris",
        id="thought_then_answer",
    ),
    pytest.param(
        ["<|channel>", "thought", "\n", "A", "<channel|>", "Mid", "<|channel>"]
        + ["thought", "\n", "B", "<channel|>", "End"],
        "AB",
        "MidEnd",
        id="multiple_blocks",
    ),
    pytest.param(
        ["thought", "\n", "Answer", " here"],
        "",
        "Answer here",
        id="bare_thought_label",
    ),
    pytest.param(
        ["<|channel>", "thought", "\n", "x", "<channel|>", "Use", " <b>", "bold"]
        + ["</b>", " or", " <|", "x", " here"],
        "x",
        "Use <b>bold</b> or <|x here",
        id="angle_brackets_in_answer",
    ),
    pytest.param(
        ["<|channel>", "thought", "\n", "still", " thinking"],
        "still thinking",
        "",
        id="unclosed_thought",
    ),
    pytest.param(
        ["<|channel>", "thought", "\n", "x", "<channel|>", "a", " <"],
        "x",
        "a <",
        id="answer_ends_with_lt",
    ),
    pytest.param(
        ["<|channel>", "thought", "\n", "x", "<channel|>", "a", " <|"],
        "x",
        "a <|",
        id="answer_ends_with_lt_pipe",
    ),
    pytest.param(
        ["<|channel>", "thought", "\n", "x", "<channel|>", "th"],
        "x",
        "th",
        id="answer_is_label_prefix",
    ),
    pytest.param(
        ["<|channel>", "thou"],
        "thou",
        "",
        id="unclosed_thought_label_prefix",
    ),
]


def _assert_no_marker_text(text: str) -> None:
    for fragment in ("<|chan", "channel", "nel>", "el|>"):
        assert fragment not in text, f"marker text {fragment!r} leaked: {text!r}"


@pytest.mark.parametrize("stop_len", [0, 1, 2, 3, 4, 5, 9, 10, 11, 20])
@pytest.mark.parametrize("token_texts, reasoning, content", SPLIT_MARKER_CASES)
def test_gemma4_streaming_stop_holdback(
    generic_tokenizer, token_texts, reasoning, content, stop_len
):
    """Every stop length must stream the same split as no stop at all."""
    parser_cls = ReasoningParserManager.get_reasoning_parser(parser_name)
    deltas = stop_holdback_deltas(token_texts, stop_len)

    got_reasoning, got_content = _stream(parser_cls(generic_tokenizer), deltas)

    assert (got_reasoning, got_content) == (reasoning, content)
    assert _stream(parser_cls(generic_tokenizer), token_texts) == (reasoning, content)
    _assert_no_marker_text(got_reasoning)
    _assert_no_marker_text(got_content)


@pytest.mark.parametrize("token_texts, reasoning, content", SPLIT_MARKER_CASES)
def test_gemma4_streaming_split_at_every_position(
    generic_tokenizer, token_texts, reasoning, content
):
    parser_cls = ReasoningParserManager.get_reasoning_parser(parser_name)
    text = "".join(token_texts)

    for i in range(1, len(text)):
        got = _stream(parser_cls(generic_tokenizer), [text[:i], text[i:]])
        assert got == (reasoning, content), f"split at {i}: {text[:i]!r}"

    assert _stream(parser_cls(generic_tokenizer), list(text)) == (reasoning, content)


def test_gemma4_is_reasoning_text_pending(generic_tokenizer):
    """Consulted once ``is_reasoning_end`` saw the end of reasoning in the ids."""
    parser = ReasoningParserManager.get_reasoning_parser(parser_name)(generic_tokenizer)
    vocab = generic_tokenizer.get_vocab()
    start, end = vocab["<|channel>"], vocab["<channel|>"]
    ids = [start, 1, end]

    # <channel|> generated but its text still held back by the detokenizer.
    assert parser.is_reasoning_text_pending("<|channel>thought\nok", ids)
    assert parser.is_reasoning_text_pending("<|channel>thought\nok<chann", ids)
    assert not parser.is_reasoning_text_pending("<|channel>thought\nok<channel|>", ids)
    # A second thought block has already been opened in the ids.
    assert parser.is_reasoning_text_pending(
        "<|channel>thought\nok<channel|><|channel>thought\nmore", ids + [start, 1]
    )
    # Reasoning ended by a tool call (no <channel|>) is never deferred.
    assert not parser.is_reasoning_text_pending("<|tool", [vocab["<|tool_call>"]])


def test_partial_marker_len():
    from vllm.reasoning.gemma4_reasoning_parser import _partial_marker_len

    markers = ("<|channel>", "<channel|>")
    assert _partial_marker_len("abc", markers) == 0
    assert _partial_marker_len("abc<", markers) == 1
    assert _partial_marker_len("abc<|chan", markers) == 6
    assert _partial_marker_len("abc<channel|", markers) == 9
    assert _partial_marker_len("abc<channel|>", markers) == 0
    assert _partial_marker_len("<b", markers) == 0
    # A complete shorter marker is not a partial one.
    assert _partial_marker_len("x<a>", ("<a>", "<bcdef>")) == 0


def test_stop_string_exempt_span():
    from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser
    from vllm.reasoning.gemma4_reasoning_parser import Gemma4ReasoningParser

    # Default: stop strings match against all generated text.
    assert ReasoningParser.stop_string_exempt_span() is None
    assert BaseThinkingReasoningParser.stop_string_exempt_span() is None
    # Gemma4: the thinking channel is exempt. Available on the class, since
    # the Responses path has no parser instance when it builds the sampling
    # params.
    assert (
        ReasoningParserManager.get_reasoning_parser("gemma4") is Gemma4ReasoningParser
    )
    assert Gemma4ReasoningParser.stop_string_exempt_span() == (
        "<|channel>",
        "<channel|>",
    )
