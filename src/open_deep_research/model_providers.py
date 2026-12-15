"""Model-provider metadata shared by configuration, runtime, and API checks."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProviderSpec:
    """Environment and runtime settings for one chat model provider."""

    name: str
    display_name: str
    api_key_env: str
    model_env: str
    default_model: str | None = None
    base_url_env: str | None = None
    base_url_aliases: tuple[str, ...] = ()
    default_base_url: str | None = None
    model_required: bool = False
    openai_compatible: bool = False
    structured_output_method: str = "json_schema"


MODEL_PROVIDERS = {
    "openai": ModelProviderSpec(
        name="openai",
        display_name="OpenAI",
        api_key_env="OPENAI_API_KEY",
        model_env="OPENAI_MODEL",
    ),
    "deepseek": ModelProviderSpec(
        name="deepseek",
        display_name="DeepSeek",
        api_key_env="DEEPSEEK_API_KEY",
        model_env="DEEPSEEK_MODEL",
        default_model="deepseek-chat",
        base_url_env="DEEPSEEK_BASE_URL",
        base_url_aliases=("DEEPSEEK_API_URL",),
        default_base_url="https://api.deepseek.com",
        openai_compatible=True,
        structured_output_method="function_calling",
    ),
    "mimo": ModelProviderSpec(
        name="mimo",
        display_name="MiMo",
        api_key_env="MIMO_API_KEY",
        model_env="MIMO_MODEL",
        base_url_env="MIMO_BASE_URL",
        model_required=True,
        openai_compatible=True,
        structured_output_method="function_calling",
    ),
}

_PROVIDER_ALIASES = {"ds": "deepseek"}


def normalize_model_provider(provider: str | None = None) -> str:
    """Return the canonical provider selected through MODEL_PROVIDER."""
    value = provider if provider is not None else os.getenv("MODEL_PROVIDER", "openai")
    normalized = value.strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


def get_model_provider_spec(provider: str | None = None) -> ModelProviderSpec | None:
    return MODEL_PROVIDERS.get(normalize_model_provider(provider))


def get_provider_model_name(provider: str | None = None) -> str | None:
    """Build the internal provider:model identifier for a selected provider."""
    spec = get_model_provider_spec(provider)
    if spec is None:
        return None
    model = (os.getenv(spec.model_env) or spec.default_model or "").strip()
    if not model:
        return None
    prefix = f"{spec.name}:"
    if model.lower().startswith(prefix):
        model = model[len(prefix):]
    return f"{spec.name}:{model}"


def get_provider_base_url(spec: ModelProviderSpec) -> str | None:
    """Return the configured compatible API URL or the provider default."""
    if not spec.base_url_env:
        return None
    configured_url = os.getenv(spec.base_url_env)
    if not configured_url:
        configured_url = next((os.getenv(name) for name in spec.base_url_aliases if os.getenv(name)), None)
    return (configured_url or spec.default_base_url or "").strip() or None


def get_missing_provider_environment(provider: str | None = None) -> list[str]:
    """List missing environment variable names without exposing their values."""
    spec = get_model_provider_spec(provider)
    if spec is None:
        return ["MODEL_PROVIDER"]
    missing = []
    if not os.getenv(spec.api_key_env):
        missing.append(spec.api_key_env)
    if spec.model_required and not (os.getenv(spec.model_env) or spec.default_model):
        missing.append(spec.model_env)
    if spec.base_url_env and not get_provider_base_url(spec):
        missing.append(spec.base_url_env)
    return missing
