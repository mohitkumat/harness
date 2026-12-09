"""Static facts about Gemini models: capabilities and list prices.

Source: Gemini API pricing page (paid tier, standard), fetched 2026-12-09. Thinking tokens bill as
output. Unknown model ids get conservative defaults and no cost (``cost_usd=None``), so cost limits
are not enforced for them.
"""

from __future__ import annotations

from dataclasses import dataclass

from harness.core import ModelCapabilities


@dataclass(frozen=True)
class ModelInfo:
    """Capabilities and per-million-token prices (USD) for one model."""

    context_window: int
    max_output_tokens: int
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float


MODELS: dict[str, ModelInfo] = {
    # Launch prices, valid through 2026-12-31. From 2027-01-01: 1.50 / 7.50 / 0.15.
    # TODO: update on 2027-01-01.
    "gemini-3.8-flash": ModelInfo(1_048_576, 65_536, 0.75, 3.75, 0.075),
    "gemini-3.5-flash-lite": ModelInfo(1_048_576, 65_536, 0.30, 2.50, 0.03),
}

DEFAULT_MODEL = "gemini-3.8-flash"

_UNKNOWN = ModelInfo(128_000, 8_192, 0.0, 0.0, 0.0)


def model_info(model: str) -> ModelInfo | None:
    """Known facts about ``model``, or ``None`` if it is not in the table."""
    return MODELS.get(model)


def capabilities(model: str) -> ModelCapabilities:
    """Canonical capabilities for ``model`` (conservative defaults for unknown ids)."""
    info = MODELS.get(model, _UNKNOWN)
    return ModelCapabilities(
        context_window=info.context_window,
        max_output_tokens=info.max_output_tokens,
        native_tools=True,
        parallel_tool_calls=True,
        vision=True,
        streaming=True,
        prompt_caching=True,  # implicit caching; reads are reported and billed
        tokenizer="approx",
    )


def cost_usd(model: str, *, input_tokens: int, output_tokens: int, cache_read: int) -> float | None:
    """List-price cost of one call, or ``None`` for a model not in the table."""
    info = MODELS.get(model)
    if info is None:
        return None
    return (
        input_tokens * info.input_per_mtok
        + output_tokens * info.output_per_mtok
        + cache_read * info.cache_read_per_mtok
    ) / 1_000_000
