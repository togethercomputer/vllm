# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, TypeVar

from fastapi import Request
from fastapi.exceptions import RequestValidationError

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
)
from vllm.entrypoints.openai.engine.protocol import DeltaMessage
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.detokenizer import STOP_EXEMPT_SPAN_KEY

if TYPE_CHECKING:
    from vllm.reasoning import ReasoningParser

# Used internally
_ChatCompletionResponseChoiceT = TypeVar(
    "_ChatCompletionResponseChoiceT",
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
)


def maybe_filter_parallel_tool_calls(
    choice: _ChatCompletionResponseChoiceT, request: ChatCompletionRequest
) -> _ChatCompletionResponseChoiceT:
    """Filter to first tool call only when parallel_tool_calls is False."""

    if request.parallel_tool_calls:
        return choice

    if isinstance(choice, ChatCompletionResponseChoice) and choice.message.tool_calls:
        choice.message.tool_calls = choice.message.tool_calls[:1]
    elif (
        isinstance(choice, ChatCompletionResponseStreamChoice)
        and choice.delta.tool_calls
    ):
        choice.delta.tool_calls = [
            tool_call for tool_call in choice.delta.tool_calls if tool_call.index == 0
        ]

    return choice


async def validate_json_request(raw_request: Request):
    content_type = raw_request.headers.get("content-type", "").lower()
    media_type = content_type.split(";", maxsplit=1)[0]
    if media_type != "application/json":
        raise RequestValidationError(
            errors=["Unsupported Media Type: Only 'application/json' is allowed"]
        )


def merge_delta_messages(
    delta_message: DeltaMessage | None, later: DeltaMessage | None
) -> DeltaMessage | None:
    """Append the reasoning, content and tool calls of ``later`` (parsed after
    ``delta_message`` within the same streamed chunk) to ``delta_message``."""
    if later is None:
        return delta_message
    if delta_message is None:
        return later
    if later.reasoning:
        delta_message.reasoning = (delta_message.reasoning or "") + later.reasoning
    if later.content:
        delta_message.content = (delta_message.content or "") + later.content
    if later.tool_calls:
        delta_message.tool_calls = delta_message.tool_calls + later.tool_calls
    return delta_message


def exempt_reasoning_from_stop_strings(
    sampling_params: SamplingParams,
    reasoning_parser: "ReasoningParser | type[ReasoningParser] | None",
) -> None:
    """Keep stop strings from matching inside the reasoning block when the
    reasoning parser delimits it with marker text in the output (see
    ``ReasoningParser.stop_string_exempt_span``). A value the request set
    itself through ``vllm_xargs`` is left as is."""
    if reasoning_parser is None or not sampling_params.stop:
        return
    span = reasoning_parser.stop_string_exempt_span()
    if span is None:
        return
    # Copy: extra_args can be the request's own vllm_xargs dict.
    extra_args = dict(sampling_params.extra_args or {})
    extra_args.setdefault(STOP_EXEMPT_SPAN_KEY, list(span))
    sampling_params.extra_args = extra_args
