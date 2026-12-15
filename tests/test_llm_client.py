"""Tests for the unified LLM client."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm.exceptions import ModelNotMappedError

from src.models.llm_client import (
    LLMClient,
    LLMClientError,
    LLMResponse,
)


@pytest.fixture
def client():
    """Return an LLMClient instance."""
    return LLMClient()


@pytest.fixture
def mock_response():
    """Return a simulated LiteLLM response."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Test response")
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=20,
            total_tokens=30,
        ),
    )


def test_generate_returns_normalized_response(
    client, mock_response
):
    """The client should return a normalized response."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ),
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.001,
        ),
    ):
        result = client.generate(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )

    assert isinstance(result, LLMResponse)
    assert result.model == "openai/gpt-4o-mini"
    assert result.content == "Test response"
    assert result.latency_seconds >= 0
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 20
    assert result.total_tokens == 30
    assert result.cost_usd == 0.001



def test_generate_passes_request_parameters(
    client, mock_response
):
    """The client should pass parameters to LiteLLM."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ) as mock_completion,
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.001,
        ),
    ):
        client.generate(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=0.5,
            max_tokens=100,
            timeout=30.0,
            num_retries=3,
        )

    mock_completion.assert_called_once_with(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello"}],
        temperature=0.5,
        timeout=30.0,
        num_retries=3,
        max_tokens=100,
    )


def test_generate_passes_extra_body_to_completion(
    client, mock_response
):
    """Provider-specific body fields should reach LiteLLM unchanged."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ) as mock_completion,
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.001,
        ),
    ):
        client.generate(
            model="zai/glm-4.5-flash",
            messages=[{"role": "user", "content": "Hello"}],
            extra_body={"thinking": {"type": "disabled"}},
        )

    assert mock_completion.call_args.kwargs["extra_body"] == {
        "thinking": {"type": "disabled"}
    }


def test_generate_uses_default_request_parameters(
    client, mock_response
):
    """The client should use default timeout and retry values."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ) as mock_completion,
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.001,
        ),
    ):
        client.generate(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )

    mock_completion.assert_called_once_with(
        model="openai/gpt-4o-mini",
        messages=[{"role": "user", "content": "Hello"}],
        temperature=0.0,
        timeout=60.0,
        num_retries=2,
    )


def test_generate_rejects_empty_model(client):
    """An empty model name should raise ValueError."""

    with pytest.raises(ValueError, match="model name"):
        client.generate(
            model="",
            messages=[{"role": "user", "content": "Hello"}],
        )


def test_generate_rejects_empty_messages(client):
    """An empty message list should raise ValueError."""

    with pytest.raises(ValueError, match="Messages"):
        client.generate(
            model="openai/gpt-4o-mini",
            messages=[],
        )


def test_generate_wraps_api_errors(client):
    """API errors should be wrapped in LLMClientError."""

    with patch(
        "src.models.llm_client.completion",
        side_effect=RuntimeError("API unavailable"),
    ), pytest.raises(LLMClientError, match="API unavailable"):
        client.generate(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )


def test_generate_handles_missing_content(client):
    """Missing response content should become an empty string."""

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None)
            )
        ],
        usage=None,
    )

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=response,
        ),
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.0,
        ),
    ):
        result = client.generate(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )

    assert result.content == ""
    assert result.prompt_tokens is None
    assert result.completion_tokens is None
    assert result.total_tokens is None


def test_generate_handles_cost_calculation_error(
    client, mock_response
):
    """A cost calculation error should not break the response."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ),
        patch(
            "src.models.llm_client.completion_cost",
            side_effect=RuntimeError("Cost unavailable"),
        ),
    ):
        result = client.generate(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello"}],
        )

    assert result.content == "Test response"
    assert result.cost_usd is None


def test_generate_omits_temperature_when_none(
    client, mock_response
):
    """Temperature should not be sent when its value is None."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ) as mock_completion,
        patch(
            "src.models.llm_client.completion_cost",
            return_value=0.001,
        ),
    ):
        client.generate(
            model="provider/model-no-default-temperature",
            messages=[{"role": "user", "content": "Hello"}],
            temperature=None,
            max_tokens=64,
            timeout=30.0,
            num_retries=3,
        )

    mock_completion.assert_called_once_with(
        model="provider/model-no-default-temperature",
        messages=[{"role": "user", "content": "Hello"}],
        timeout=30.0,
        num_retries=3,
        max_tokens=64,
    )


def test_generate_handles_model_not_mapped_cost_error(
    client, mock_response
):
    """ModelNotMappedError from cost calculation should not fail generation."""

    with (
        patch(
            "src.models.llm_client.completion",
            return_value=mock_response,
        ),
        patch(
            "src.models.llm_client.completion_cost",
            side_effect=ModelNotMappedError("Cost unavailable"),
        ),
    ):
        result = client.generate(
            model="provider/unknown-model",
            messages=[{"role": "user", "content": "Hello"}],
        )

    assert result.content == "Test response"
    assert result.cost_usd is None
