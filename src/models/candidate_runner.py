"""Run a candidate model through the unified LLM client."""

import os

from src.models.candidate_models import get_candidate_model
from src.models.llm_client import LLMClient, LLMResponse


def generate_candidate(
    provider: str,
    messages: list[dict[str, str]],
    client: LLMClient | None = None,
    *,
    max_tokens: int | None = None,
    num_retries: int | None = None,
    timeout: float | None = None,
) -> LLMResponse:
    """Generate a response using the selected candidate model."""

    config = get_candidate_model(provider)

    if not os.getenv(config.api_key_env):
        raise ValueError(
            f"Missing API key. Configure the "
            f"{config.api_key_env} environment variable."
        )

    llm_client = client or LLMClient()

    request_params = {
        "model": config.model_id,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens if max_tokens is None else max_tokens,
    }

    if num_retries is not None:
        request_params["num_retries"] = num_retries

    if timeout is not None:
        request_params["timeout"] = timeout

    return llm_client.generate(**request_params)
