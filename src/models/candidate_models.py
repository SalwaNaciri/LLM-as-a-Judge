"""Configuration of the three candidate LLMs used in the benchmark."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CandidateModel:
    """Configuration for a candidate language model."""

    name: str
    provider: str
    model_id: str
    api_key_env: str
    temperature: float | None = 0.0
    max_tokens: int = 1024
    empty_retry_max_tokens: int | None = None
    min_interval_s: float = 0.0
    timeout_s: float = 60.0
    max_calls: int | None = None
    extra_body: dict[str, Any] | None = None


CANDIDATE_MODELS: dict[str, CandidateModel] = {
    "groq": CandidateModel(
        name="Groq",
        provider="groq",
        model_id="groq/openai/gpt-oss-120b",
        api_key_env="GROQ_API_KEY",
        temperature=0.0,
    ),
    "zai": CandidateModel(
        name="Z.AI",
        provider="zai",
        model_id="zai/glm-4.5-flash",
        api_key_env="ZAI_API_KEY",
        temperature=0.0,
        max_tokens=4096,
        empty_retry_max_tokens=8192,
        min_interval_s=5.0,
        timeout_s=180.0,
    ),
    "cohere": CandidateModel(
        name="Cohere",
        provider="cohere",
        model_id="cohere/command-r7b-12-2024",
        api_key_env="COHERE_API_KEY",
        temperature=0.0,
        min_interval_s=3.2,
    ),
}


def get_candidate_model(provider: str) -> CandidateModel:
    """Return a candidate model configuration by provider."""

    normalized_provider = provider.strip().lower()

    try:
        return CANDIDATE_MODELS[normalized_provider]
    except KeyError:
        available = ", ".join(CANDIDATE_MODELS)
        raise ValueError(
            f"Unknown provider '{provider}'. Available providers: {available}"
        ) from None


def list_candidate_models() -> list[CandidateModel]:
    """Return all configured candidate models."""

    return list(CANDIDATE_MODELS.values())
