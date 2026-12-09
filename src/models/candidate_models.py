"""Configuration of the three candidate LLMs used in the benchmark."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateModel:
    """Configuration for a candidate language model."""

    name: str
    provider: str
    model_id: str
    api_key_env: str
    temperature: float | None = 0.0
    max_tokens: int = 1024


CANDIDATE_MODELS: dict[str, CandidateModel] = {
    "sambanova": CandidateModel(
        name="SambaNova",
        provider="sambanova",
        model_id="sambanova/gemma-4-31B-it",
        api_key_env="SAMBANOVA_API_KEY",
        temperature=0.0,
    ),
    "groq": CandidateModel(
        name="Groq",
        provider="groq",
        model_id="groq/openai/gpt-oss-120b",
        api_key_env="GROQ_API_KEY",
        temperature=0.0,
    ),
    "gemini": CandidateModel(
        name="Google Gemini",
        provider="gemini",
        model_id="gemini/gemini-3.8-flash",
        api_key_env="GEMINI_API_KEY",
        temperature=None,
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
