"""LLM-assisted data synthesis through approved inference providers."""

from .client import (
    PROVIDER_BASE_URLS,
    PROVIDER_KEY_ENVS,
    LLMConfig,
    LLMError,
    LLMResponse,
    LLMUsage,
    OpenAICompatibleLLM,
    make_llm,
)
from .prompts import (
    PROMPT_VERSION,
    REQUEST_BUILDERS,
    PromptBundle,
    build_question_variation_request,
    build_reasoning_request,
    build_verification_request,
)

__all__ = [
    "PROMPT_VERSION",
    "PROVIDER_BASE_URLS",
    "PROVIDER_KEY_ENVS",
    "REQUEST_BUILDERS",
    "LLMConfig",
    "LLMError",
    "LLMResponse",
    "LLMUsage",
    "OpenAICompatibleLLM",
    "PromptBundle",
    "build_question_variation_request",
    "build_reasoning_request",
    "build_verification_request",
    "make_llm",
]
