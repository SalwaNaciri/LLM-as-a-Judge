"""Tests for the candidate model runner."""

from types import SimpleNamespace
from unittest.mock import patch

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
    ("provider", "model_id", "api_key_env", "max_tokens"),
    [
        (
            "groq",
            "groq/openai/gpt-oss-120b",
            "GROQ_API_KEY",
            1024,
        ),
        (
            "zai",
            "zai/glm-4.5-flash",
            "ZAI_API_KEY",
            4096,
        ),
        (
            "cohere",
            "cohere/command-r7b-12-2024",
            "COHERE_API_KEY",
            1024,
        ),
    ],
)
def test_generate_candidate_routes_to_correct_model(
    provider, model_id, api_key_env, max_tokens, monkeypatch
):
    monkeypatch.setenv(api_key_env, "test-key")
    client = FakeLLMClient()
    messages = [{"role": "user", "content": "Hello"}]

    response = generate_candidate(provider, messages, client=client)

    assert response.model == model_id
    assert response.content == "Test response"
    assert client.received_params["model"] == model_id
    assert client.received_params["messages"] == messages
    assert client.received_params["temperature"] == 0.0
    assert client.received_params["max_tokens"] == max_tokens
    assert "extra_body" not in client.received_params


def test_generate_candidate_uses_configured_timeout(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")
    client = FakeLLMClient()

    generate_candidate(
        "zai",
        [{"role": "user", "content": "Hello"}],
        client=client,
    )

    assert client.received_params["timeout"] == 180.0


def test_generate_candidate_forwards_extra_body(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")
    client = FakeLLMClient()
    thinking = {"thinking": {"type": "disabled"}}

    generate_candidate(
        "zai",
        [{"role": "user", "content": "Hello"}],
        client=client,
        extra_body=thinking,
    )

    assert client.received_params["extra_body"] == thinking


def test_extra_body_reaches_completion_kwargs(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Test response")
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
        ),
    )
    thinking = {"thinking": {"type": "disabled"}}

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=response,
        ) as mock_completion,
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.0,
        ),
    ):
        generate_candidate(
            "zai",
            [{"role": "user", "content": "Hello"}],
            extra_body=thinking,
        )

    assert mock_completion.call_args.kwargs["extra_body"] == thinking
    assert mock_completion.call_args.kwargs["timeout"] == 180.0


def test_generate_candidate_allows_request_overrides(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "test-key")
    client = FakeLLMClient()
    messages = [{"role": "user", "content": "Hello"}]

    generate_candidate(
        "zai",
        messages,
        client=client,
        max_tokens=8192,
        num_retries=0,
        timeout=30.0,
    )

    assert client.received_params["max_tokens"] == 8192
    assert client.received_params["num_retries"] == 0
    assert client.received_params["timeout"] == 30.0


def test_generate_candidate_fails_when_api_key_is_missing(monkeypatch):
    monkeypatch.delenv("COHERE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Missing API key"):
        generate_candidate(
            "cohere",
            [{"role": "user", "content": "Hello"}],
            client=FakeLLMClient(),
        )
