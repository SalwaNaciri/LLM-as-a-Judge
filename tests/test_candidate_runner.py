
"""Tests for the candidate model runner."""

import pytest

from src.models.candidate_runner import generate_candidate
from src.models.llm_client import LLMResponse


class FakeLLMClient:
    """Fake client to test routing without real API calls."""

    def __init__(self):
        self.received_params = None

    def generate(self, **kwargs):
        self.received_params = kwargs
        return LLMResponse(
            model=kwargs["model"],
            content="Test response",
            latency_seconds=0.1,
        )


@pytest.mark.parametrize(
    ("provider", "model_id", "api_key_env"),
    [
    (
        "sambanova",
        "sambanova/gemma-4-31B-it",
        "SAMBANOVA_API_KEY",
    ),
    (
        "groq",
        "groq/openai/gpt-oss-120b",
        "GROQ_API_KEY",
    ),
    (
        "gemini",
        "gemini/gemini-3.8-flash",
        "GEMINI_API_KEY",
    ),
],
)
def test_generate_candidate_routes_to_correct_model(
    provider, model_id, api_key_env, monkeypatch
):
    monkeypatch.setenv(api_key_env, "test-key")
    client = FakeLLMClient()
    messages = [{"role": "user", "content": "Hello"}]

    response = generate_candidate(provider, messages, client=client)

    assert response.model == model_id
    assert response.content == "Test response"
    assert client.received_params["model"] == model_id
    assert client.received_params["messages"] == messages
    if provider == "gemini":
       assert client.received_params["temperature"] is None
    else:
       assert client.received_params["temperature"] == 0.0
       assert client.received_params["max_tokens"] == 1024


def test_generate_candidate_fails_when_api_key_is_missing(monkeypatch):
    monkeypatch.delenv("SAMBANOVA_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Missing API key"):
        generate_candidate(
            "sambanova",
            [{"role": "user", "content": "Hello"}],
            client=FakeLLMClient(),
        )
