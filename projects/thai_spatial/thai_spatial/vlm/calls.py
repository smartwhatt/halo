"""Convert provider responses into schema-visible call accounting."""

from __future__ import annotations

from ..schemas.qa import VlmCall
from .contracts import VisionResponse


def call_info(response: VisionResponse, *, prompt_version: str) -> VlmCall:
    """Build the `VlmCall` record a QA/vlm record stores for one provider call."""
    return VlmCall(
        provider=response.provider,
        model=response.model,
        prompt_version=prompt_version,
        tokens_in=response.tokens_in,
        tokens_out=response.tokens_out,
        cost_usd=response.cost_usd,
        latency_seconds=response.latency_seconds,
    )
