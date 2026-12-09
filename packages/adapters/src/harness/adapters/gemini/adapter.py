"""``ModelAdapter`` for the Gemini API (Google AI Studio keys) via the official ``google-genai`` SDK."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from harness.adapters.gemini import models, translate
from harness.core import (
    Delta,
    ModelCapabilities,
    ModelError,
    ModelRequest,
    ModelResponse,
    StopDelta,
    TextDelta,
)

DEFAULT_IDLE_TIMEOUT_S = 120.0
"""Thinking models can be silent for a while before the first byte; allow for that."""


class GeminiConfig(BaseModel):
    """Adapter settings. ``api_key`` falls back to the SDK's ``GEMINI_API_KEY`` env var."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = models.DEFAULT_MODEL
    api_key: SecretStr | None = None
    base_url: str | None = None
    max_output_tokens: int = Field(default=64_000, gt=0)
    timeout_s: float = Field(default=600.0, gt=0)
    idle_timeout_s: float = Field(
        default=DEFAULT_IDLE_TIMEOUT_S,
        gt=0,
        description="Max silence between received bytes (HTTP read timeout). Catches stalled calls.",
    )
    max_retries: int = Field(default=2, ge=0)


class _TimeoutTransport(httpx2.AsyncBaseTransport):
    """Applies our connect/read timeouts to every request.

    The SDK passes its own per-request timeout, which is all-or-nothing and, when set, also asks
    the server to abort the whole generation after that many seconds. We leave the SDK's unset and
    put a real read (idle) timeout on the request here instead.
    """

    def __init__(self, inner: httpx2.AsyncBaseTransport, timeout: httpx2.Timeout) -> None:
        self._inner = inner
        self._timeout = timeout.as_dict()

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        request.extensions = {**request.extensions, "timeout": self._timeout}
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class GeminiAdapter:
    """Gemini models. Text streams live; the final ``StopDelta`` carries the assembled message.

    Thought signatures come back as ``ReasoningPart`` (source ``"gemini"``) and are replayed on the
    part they signed (see ``translate``).
    """

    def __init__(
        self,
        config: GeminiConfig | None = None,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        """``transport`` is for tests (cassette replay); production uses a real HTTP transport."""
        self.config = cfg = config or GeminiConfig()
        timeout = httpx2.Timeout(cfg.timeout_s, read=cfg.idle_timeout_s)
        http = httpx2.AsyncClient(
            transport=_TimeoutTransport(transport or httpx2.AsyncHTTPTransport(), timeout),
            timeout=timeout,
        )
        self._client = genai.Client(
            api_key=cfg.api_key.get_secret_value() if cfg.api_key else None,
            http_options=types.HttpOptions(
                base_url=cfg.base_url,
                httpx_async_client=http,
                retry_options=types.HttpRetryOptions(attempts=cfg.max_retries + 1),
            ),
        ).aio
        self._capabilities = models.capabilities(cfg.model)

    @property
    def capabilities(self) -> ModelCapabilities:
        """Capabilities of the configured model."""
        return self._capabilities

    def _config(self, request: ModelRequest) -> types.GenerateContentConfig:
        config = types.GenerateContentConfig(
            system_instruction=request.system or None,
            max_output_tokens=request.max_output_tokens or self.config.max_output_tokens,
            temperature=request.temperature,
            stop_sequences=request.stop_sequences or None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if request.tools:
            config.tools = list(translate.to_tools(request.tools))
            config.tool_config = translate.to_tool_config(request.tool_choice)
        return config

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """One non-streaming model call."""
        try:
            # The SDK types accept PIL images (unknown without Pillow); we never pass any.
            response = await self._client.models.generate_content(  # pyright: ignore[reportUnknownMemberType]
                model=self.config.model,
                contents=list(translate.to_contents(request.messages)),
                config=self._config(request),
            )
        except (errors.APIError, httpx2.TransportError) as e:
            raise translate.to_model_error(e) from e
        return translate.from_response(response, self.config.model)

    async def stream(self, request: ModelRequest) -> AsyncIterator[Delta]:
        """Stream text live; the final ``StopDelta`` carries the assembled message."""
        parts: list[types.Part] = []
        last: types.GenerateContentResponse | None = None
        finish: str | None = None
        try:
            chunks = await self._client.models.generate_content_stream(  # pyright: ignore[reportUnknownMemberType]
                model=self.config.model,
                contents=list(translate.to_contents(request.messages)),
                config=self._config(request),
            )
            async for chunk in chunks:
                last = chunk
                candidate = chunk.candidates[0] if chunk.candidates else None
                finish = translate.finish_name(candidate) or finish
                for part in (
                    candidate.content.parts if candidate and candidate.content else None
                ) or []:
                    parts.append(part)
                    if part.text and not part.thought:
                        yield TextDelta(text=part.text)
        except (errors.APIError, httpx2.TransportError) as e:
            raise translate.to_model_error(e) from e

        if last is None:
            raise ModelError(
                "model stream ended without any chunk", retryable=True, provider=translate.SOURCE
            )
        response_id = last.response_id or ""
        message = translate.from_parts(parts, response_id)
        yield StopDelta(
            stop_reason=translate.stop_reason(finish, has_tool_calls=bool(message.tool_calls)),
            usage=translate.to_usage(last.usage_metadata, self.config.model),
            model=last.model_version or self.config.model,
            response_id=last.response_id,
            message=message,
        )
