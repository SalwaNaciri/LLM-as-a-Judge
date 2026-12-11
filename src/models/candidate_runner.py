"""Run a candidate model through the unified LLM client."""

import os

from src.models.candidate_models import get_candidate_model
from src.models.llm_client import LLMClient, LLMResponse


def generate_candidate(
    provider: str,
    messages: list[dict[str, str]],
    client: LLMClient | None = None,
) -> LLMResponse:
    """Generate a response using the selected candidate model."""

    config = get_candidate_model(provider)

    if not os.getenv(config.api_key_env):
        raise ValueError(
            f"Missing API key. Configure the "
            f"{config.api_key_env} environment variable."
        )

    llm_client = client or LLMClient()

    return llm_client.generate(
        model=config.model_id,
        messages=messages,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
