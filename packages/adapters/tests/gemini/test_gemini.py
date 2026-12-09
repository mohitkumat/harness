"""Gemini adapter unit tests with hand-written payloads (no network)."""

import base64
import json
from collections.abc import Mapping

import httpx2
import pytest
from google.genai import errors, types

from harness.adapters.gemini import GeminiAdapter, GeminiConfig
from harness.adapters.gemini import translate as t
from harness.core import (
    Message,
    ModelError,
    ModelRequest,
    ReasoningPart,
    StopReason,
    TextPart,
    Tool,
    ToolCall,
    ToolResult,
    collect_stream,
)

SIG = b"\x00\x01signed-bytes\xff"
SIG_B64 = base64.b64encode(SIG).decode()
WEATHER = Tool(name="get_weather", description="Weather.", input_schema={"type": "object"})


def _response_json(parts: list[Mapping[str, object]], finish: str = "STOP") -> dict[str, object]:
    return {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}],
        "usageMetadata": {
            "promptTokenCount": 1_000,
            "cachedContentTokenCount": 400,
            "candidatesTokenCount": 50,
            "thoughtsTokenCount": 150,
        },
        "modelVersion": "gemini-3.8-flash",
        "responseId": "resp1",
    }


def _adapter(handler: httpx2.MockTransport) -> GeminiAdapter:
    return GeminiAdapter(GeminiConfig(api_key="k", max_retries=0), transport=handler)  # pyright: ignore[reportArgumentType]


# ----------------------------------------------------------------------------- response → canonical


def test_signature_becomes_reasoning_part_before_the_signed_call() -> None:
    parts = [
        types.Part(text="Checking. "),
        types.Part(
            function_call=types.FunctionCall(name="get_weather", args={"city": "Paris"}),
            thought_signature=SIG,
        ),
        types.Part(function_call=types.FunctionCall(name="get_weather", args={"city": "Tokyo"})),
    ]

    msg = t.from_parts(parts, "resp1")

    assert msg.content == [
        TextPart(text="Checking. "),
        ReasoningPart(source="gemini", data={"thought_signature": SIG_B64}),
        ToolCall(id="harness_gemini_resp1_0", name="get_weather", arguments={"city": "Paris"}),
        ToolCall(id="harness_gemini_resp1_1", name="get_weather", arguments={"city": "Tokyo"}),
    ]


def test_unsigned_text_chunks_merge_and_api_ids_are_kept() -> None:
    parts = [
        types.Part(text="1 2 "),
        types.Part(text="3"),
        types.Part(function_call=types.FunctionCall(id="abc", name="f", args={})),
    ]

    msg = t.from_parts(parts, "r")

    assert msg.text == "1 2 3"
    assert len([p for p in msg.content if isinstance(p, TextPart)]) == 1
    assert msg.tool_calls[0].id == "abc"


def test_history_round_trip_is_byte_exact() -> None:
    parts = [
        types.Part(thought=True, text="thinking…", thought_signature=b"t"),
        types.Part(text="Sure.", thought_signature=SIG),
        types.Part(function_call=types.FunctionCall(id="c1", name="f", args={"a": 1})),
        types.Part(text="", thought_signature=b"tail"),
    ]

    (content,) = t.to_contents([t.from_parts(parts, "r")])

    assert content.role == "model"
    assert content.parts == parts


def test_stop_reason_mapping() -> None:
    assert t.stop_reason("STOP", has_tool_calls=True) == StopReason.TOOL_USE
    assert t.stop_reason("STOP", has_tool_calls=False) == StopReason.END_TURN
    assert t.stop_reason("MAX_TOKENS", has_tool_calls=False) == StopReason.MAX_TOKENS
    assert t.stop_reason("SAFETY", has_tool_calls=False) == StopReason.CONTENT_FILTER
    assert t.stop_reason("MALFORMED_FUNCTION_CALL", has_tool_calls=False) == StopReason.OTHER


def test_usage_excludes_cache_reads_from_input_and_bills_thinking_as_output() -> None:
    meta = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=1_000,
        cached_content_token_count=400,
        candidates_token_count=50,
        thoughts_token_count=150,
    )

    usage = t.to_usage(meta, "gemini-3.8-flash")

    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (600, 400, 200)
    assert usage.cost_usd == pytest.approx((600 * 0.75 + 400 * 0.075 + 200 * 3.75) / 1e6)
    assert t.to_usage(meta, "unknown-model").cost_usd is None


def test_blocked_prompt_is_a_content_filter_stop() -> None:
    response = types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),  # pyright: ignore[reportArgumentType]
    )

    result = t.from_response(response, "gemini-3.8-flash")

    assert result.stop_reason == StopReason.CONTENT_FILTER
    assert result.message.content == []


# ----------------------------------------------------------------------------- canonical → request


def test_tool_results_carry_name_and_error_and_drop_synthetic_ids() -> None:
    history = [
        Message.user("weather?"),
        Message(
            role="assistant",
            content=[
                ToolCall(id="harness_gemini_r_0", name="get_weather", arguments={"city": "Paris"}),
                ToolCall(id="real-id", name="get_time", arguments={}),
            ],
        ),
        Message(
            role="tool",
            content=[
                ToolResult(tool_call_id="harness_gemini_r_0", content="down", is_error=True),
                ToolResult(tool_call_id="real-id", content=""),
            ],
        ),
        Message.user("and?"),
    ]

    user, model, results = t.to_contents(history)

    assert model.parts is not None
    assert model.parts[0].function_call is not None
    assert model.parts[0].function_call.id is None
    assert results.role == "user"
    assert results.parts is not None
    first, second, follow_up = results.parts  # the next user turn is merged in
    assert first.function_response == types.FunctionResponse(
        name="get_weather", response={"error": "down"}
    )
    assert second.function_response == types.FunctionResponse(
        id="real-id", name="get_time", response={"output": "(no output)"}
    )
    assert follow_up.text == "and?"
    assert user.parts == [types.Part(text="weather?")]


def test_other_providers_reasoning_is_dropped() -> None:
    msg = Message(
        role="assistant",
        content=[ReasoningPart(source="anthropic", data={"x": 1}), TextPart(text="hi")],
    )

    (content,) = t.to_contents([msg])

    assert content.parts == [types.Part(text="hi")]


def test_tool_result_without_matching_call_is_an_error() -> None:
    orphan = Message(role="tool", content=[ToolResult(tool_call_id="nope", content="x")])

    with pytest.raises(ModelError, match="no matching tool call"):
        t.to_contents([orphan])


def test_tool_choice_mapping() -> None:
    config = t.to_tool_config("required").function_calling_config
    assert config is not None
    assert config.mode == types.FunctionCallingConfigMode.ANY


# ----------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (404, False), (429, True), (503, True)]
)
def test_api_errors_map_to_model_error(status: int, retryable: bool) -> None:
    error = errors.APIError(status, {"error": {"message": "boom", "status": "X"}})

    mapped = t.to_model_error(error)

    assert mapped.status_code == status
    assert mapped.retryable is retryable
    assert mapped.provider == "gemini"


def test_transport_errors_are_retryable() -> None:
    assert t.to_model_error(httpx2.ConnectError("refused")).retryable


# ----------------------------------------------------------------------------- adapter over HTTP


async def test_complete_sends_system_tools_and_config() -> None:
    sent: list[dict[str, object]] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.read()))
        part = {
            "functionCall": {"name": "get_weather", "args": {"city": "Paris"}},
            "thoughtSignature": SIG_B64,
        }
        return httpx2.Response(200, json=_response_json([part]))

    response = await _adapter(httpx2.MockTransport(handle)).complete(
        ModelRequest(system="be terse", messages=[Message.user("hi")], tools=[WEATHER])
    )

    assert response.stop_reason == StopReason.TOOL_USE
    assert response.message.tool_calls[0].arguments == {"city": "Paris"}
    assert response.usage.output_tokens == 200
    (body,) = sent
    assert body["systemInstruction"] == {"parts": [{"text": "be terse"}], "role": "user"}
    assert body["tools"] == [
        {
            "functionDeclarations": [
                {
                    "name": "get_weather",
                    "description": "Weather.",
                    "parameters_json_schema": {"type": "object"},  # SDK sends snake_case
                }
            ]
        }
    ]


async def test_stream_yields_text_live_and_assembles_the_message() -> None:
    chunks = [
        {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "1 2 "}]}}],
            "responseId": "r",
        },
        _response_json([{"text": "3", "thoughtSignature": SIG_B64}]),
    ]
    sse = "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks)

    def handle(request: httpx2.Request) -> httpx2.Response:
        assert "streamGenerateContent" in request.url.path
        return httpx2.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    seen: list[str] = []

    async def on_text(text: str) -> None:
        seen.append(text)

    adapter = _adapter(httpx2.MockTransport(handle))
    response = await collect_stream(
        adapter.stream(ModelRequest(messages=[Message.user("count")])), on_text
    )

    assert seen == ["1 2 ", "3"]
    assert response.message.text == "1 2 3"
    assert (
        ReasoningPart(source="gemini", data={"thought_signature": SIG_B64})
        in response.message.content
    )
    assert response.stop_reason == StopReason.END_TURN
    assert response.usage.cache_read_tokens == 400


async def test_http_error_becomes_model_error() -> None:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            404, json={"error": {"code": 404, "message": "no model", "status": "NOT_FOUND"}}
        )

    with pytest.raises(ModelError) as info:
        await _adapter(httpx2.MockTransport(handle)).complete(
            ModelRequest(messages=[Message.user("hi")])
        )

    assert info.value.status_code == 404
    assert not info.value.retryable
