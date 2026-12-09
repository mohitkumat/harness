"""Gemini API adapter (``google-genai`` SDK)."""

from harness.adapters.gemini.adapter import GeminiAdapter, GeminiConfig
from harness.adapters.gemini.models import DEFAULT_MODEL

__all__ = ["DEFAULT_MODEL", "GeminiAdapter", "GeminiConfig"]
