"""Canonical ↔ Gemini API translation. Pure functions, no I/O.

Gemini quirks handled here:

- **Thought signatures.** Gemini signs some response parts (function calls, sometimes text) with an
  opaque ``thought_signature`` that must be sent back on the same part. A signature travels as a
  ``ReasoningPart(source="gemini", data={"thought_signature": <base64>})`` placed directly before
  the part it signs. Thought-summary parts (``thought=True``) become a ``ReasoningPart`` of their
  own and are replayed verbatim.
- **Call ids.** The API may omit function-call ids. Missing ids are derived from the response id
  and the call's index (deterministic, so cassettes replay) and carry a prefix so they are never
  sent back to the API as if they were Gemini's.
- **Tool results** need the function name, which ``ToolResult`` doesn't carry. It is looked up from
  the matching ``ToolCall`` earlier in the history. Errors are sent as ``{"error": ...}``, output
  as ``{"output": ...}``, Gemini's documented convention.
- **Usage.** ``prompt_token_count`` includes cached tokens; canonical ``input_tokens`` does not.
  Thinking tokens are counted (and billed) as output.
"""

from __future__ import annotations

import base64
from collections.abc import Iterable
from typing import Literal

import httpx2
from google.genai import errors, types
from pydantic import JsonValue

from harness.adapters.gemini.models import cost_usd
from harness.core import (
    ImagePart,
    Message,
    ModelError,
    ModelResponse,
    ReasoningPart,
    StopReason,
    TextPart,
    Tool,
    ToolCall,
    ToolResult,
    Usage,
)

SOURCE = "gemini"
"""``ReasoningPart.source`` for parts this adapter produced and may replay."""

SYNTHETIC_ID_PREFIX = "harness_gemini_"
"""Prefix of call ids the adapter made up because the API sent none. Never sent to the API."""

_SIGNATURE = "thought_signature"

_FILTERED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "MODEL_ARMOR"}


# ----------------------------------------------------------------------------- request


def _user_part(part: TextPart | ImagePart) -> types.Part | None:
    if isinstance(part, TextPart):
        return types.Part(text=part.text) if part.text else None
    if part.data is not None:
        blob = types.Blob(data=base64.b64decode(part.data), mime_type=part.media_type)
        return types.Part(inline_data=blob)
    return types.Part(file_data=types.FileData(file_uri=part.url, mime_type=part.media_type))


def _signature(data: dict[str, JsonValue]) -> bytes | None:
    raw = data.get(_SIGNATURE)
    return base64.b64decode(raw) if isinstance(raw, str) else None


def _assistant_parts(msg: Message) -> list[types.Part]:
    """Replay an assistant turn, re-attaching each signature to the part that follows it."""
    out: list[types.Part] = []
    pending: bytes | None = None
    for part in msg.content:
        match part:
            case ReasoningPart(source=source, data=data) if source == SOURCE:
                if data.get("thought") is True:
                    text = data.get("text")
                    out.append(
                        types.Part(
                            thought=True,
                            text=text if isinstance(text, str) else "",
                            thought_signature=_signature(data),
                        )
                    )
                else:
                    pending = _signature(data)
            case ReasoningPart():
                pass  # another provider's reasoning means nothing to Gemini
            case TextPart(text=text):
                if text or pending is not None:  # a signed empty part is replayed as is
                    out.append(types.Part(text=text, thought_signature=pending))
                pending = None
            case ToolCall(id=call_id, name=name, arguments=arguments):
                call = types.FunctionCall(id=_api_id(call_id), name=name, args=dict(arguments))
                out.append(types.Part(function_call=call, thought_signature=pending))
                pending = None
            case _:
                raise ModelError(f"cannot send {part.type!r} content in an assistant message")
    return out


def _api_id(call_id: str) -> str | None:
    return None if call_id.startswith(SYNTHETIC_ID_PREFIX) else call_id


def _tool_parts(msg: Message, names: dict[str, str]) -> list[types.Part]:
    out: list[types.Part] = []
    for part in msg.content:
        if not isinstance(part, ToolResult):
            raise ModelError(f"cannot send {part.type!r} content in a tool message")
        name = names.get(part.tool_call_id)
        if name is None:
            raise ModelError(f"tool result {part.tool_call_id!r} has no matching tool call")
        content = part.content or "(no output)"
        response = types.FunctionResponse(
            id=_api_id(part.tool_call_id),
            name=name,
            response={"error": content} if part.is_error else {"output": content},
        )
        out.append(types.Part(function_response=response))
    return out


def to_contents(messages: list[Message]) -> list[types.Content]:
    """Translate canonical history. Tool results become a user turn of ``function_response`` parts.

    Adjacent turns with the same role are merged. The output is a pure function of the input, so
    an append-only history yields an append-only request prefix (implicit caching).
    """
    names: dict[str, str] = {}
    out: list[types.Content] = []
    for msg in messages:
        match msg.role:
            case "user":
                parts = [
                    p
                    for c in msg.content
                    if isinstance(c, TextPart | ImagePart) and (p := _user_part(c)) is not None
                ]
                role = "user"
            case "assistant":
                names.update((c.id, c.name) for c in msg.tool_calls)
                parts = _assistant_parts(msg)
                role = "model"
            case "tool":
                parts = _tool_parts(msg, names)
                role = "user"
        if not parts:
            continue  # the API rejects empty turns
        if out and out[-1].role == role:
            out[-1] = types.Content(role=role, parts=[*(out[-1].parts or []), *parts])
        else:
            out.append(types.Content(role=role, parts=parts))
    return out


def to_tools(tools: list[Tool]) -> list[types.Tool]:
    """All tools as function declarations of a single ``Tool``, schemas passed as JSON Schema."""
    declarations = [
        types.FunctionDeclaration(
            name=t.name, description=t.description, parameters_json_schema=t.input_schema
        )
        for t in tools
    ]
    return [types.Tool(function_declarations=declarations)]


def to_tool_config(choice: Literal["auto", "none", "required"]) -> types.ToolConfig:
    """Map canonical tool choice: ``required`` → ``ANY``."""
    mode = {
        "auto": types.FunctionCallingConfigMode.AUTO,
        "none": types.FunctionCallingConfigMode.NONE,
        "required": types.FunctionCallingConfigMode.ANY,
    }[choice]
    return types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode))


# ----------------------------------------------------------------------------- response


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def from_parts(parts: Iterable[types.Part], response_id: str) -> Message:
    """Build the assistant message from response parts, in order.

    Consecutive unsigned text parts are merged (streaming splits text across chunks).
    """
    content: list[TextPart | ReasoningPart | ToolCall] = []
    calls = 0
    for part in parts:
        sig = part.thought_signature
        if part.thought:
            data: dict[str, JsonValue] = {"thought": True, "text": part.text or ""}
            if sig is not None:
                data[_SIGNATURE] = _b64(sig)
            content.append(ReasoningPart(source=SOURCE, data=data, text=part.text or ""))
            continue
        if sig is not None:
            content.append(ReasoningPart(source=SOURCE, data={_SIGNATURE: _b64(sig)}))
        if part.function_call is not None:
            fc = part.function_call
            content.append(
                ToolCall(
                    id=fc.id or f"{SYNTHETIC_ID_PREFIX}{response_id}_{calls}",
                    name=fc.name or "",
                    arguments=dict(fc.args or {}),
                )
            )
            calls += 1
        elif part.text is not None:
            last = content[-1] if content else None
            if sig is None and isinstance(last, TextPart):
                content[-1] = TextPart(text=last.text + part.text)
            else:
                content.append(TextPart(text=part.text))
    return Message(role="assistant", content=list(content))


def stop_reason(finish_reason: str | None, *, has_tool_calls: bool) -> StopReason:
    """Map ``finish_reason``. A reply with tool calls is always ``TOOL_USE``."""
    if has_tool_calls:
        return StopReason.TOOL_USE
    if finish_reason == "STOP":
        return StopReason.END_TURN
    if finish_reason == "MAX_TOKENS":
        return StopReason.MAX_TOKENS
    if finish_reason in _FILTERED:
        return StopReason.CONTENT_FILTER
    return StopReason.OTHER


def to_usage(meta: types.GenerateContentResponseUsageMetadata | None, model: str) -> Usage:
    """Canonical usage. ``input_tokens`` excludes cache reads; output includes thinking."""
    if meta is None:
        return Usage()
    cached = meta.cached_content_token_count or 0
    input_tokens = (meta.prompt_token_count or 0) - cached
    output_tokens = (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached,
        cost_usd=cost_usd(
            model, input_tokens=input_tokens, output_tokens=output_tokens, cache_read=cached
        ),
    )


def finish_name(candidate: types.Candidate | None) -> str | None:
    """Return the candidate's finish reason as a plain string, if any."""
    reason = candidate.finish_reason if candidate is not None else None
    return reason.value if reason is not None else None


def from_response(response: types.GenerateContentResponse, model: str) -> ModelResponse:
    """Translate a complete (non-streaming) response. A blocked prompt is a ``CONTENT_FILTER`` stop."""
    response_id = response.response_id or ""
    candidate = response.candidates[0] if response.candidates else None
    parts = candidate.content.parts if candidate and candidate.content else None
    message = from_parts(parts or [], response_id)
    blocked = candidate is None and response.prompt_feedback is not None
    return ModelResponse(
        message=message,
        stop_reason=StopReason.CONTENT_FILTER
        if blocked
        else stop_reason(finish_name(candidate), has_tool_calls=bool(message.tool_calls)),
        usage=to_usage(response.usage_metadata, model),
        model=response.model_version or model,
        response_id=response.response_id,
    )


# ----------------------------------------------------------------------------- errors


def to_model_error(error: errors.APIError | httpx2.TransportError) -> ModelError:
    """Map SDK and transport errors. Timeouts, connection errors, 408/409/429 and 5xx are retryable."""
    if isinstance(error, httpx2.TransportError):  # includes timeouts
        return ModelError(
            f"connection error: {type(error).__name__}: {error}", retryable=True, provider=SOURCE
        )
    status = error.code
    return ModelError(
        f"HTTP {status}: {error.message}",
        retryable=status in (408, 409, 429) or status >= 500,
        status_code=status,
        provider=SOURCE,
    )
