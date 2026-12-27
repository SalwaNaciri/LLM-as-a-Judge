"""Tests for candidate LLM configurations."""

import pytest

from src.models.candidate_models import (
    CANDIDATE_MODELS,
    get_candidate_model,
    list_candidate_models,
)


def test_three_candidate_models_are_configured():
    assert len(CANDIDATE_MODELS) == 3


@pytest.mark.parametrize(
    ("provider", "expected_model", "expected_key", "expected_max_tokens"),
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
def test_candidate_model_configuration(
    provider, expected_model, expected_key, expected_max_tokens
):
    model = get_candidate_model(provider)

    assert model.model_id == expected_model
    assert model.api_key_env == expected_key
    assert model.temperature == 0.0
    assert model.max_tokens == expected_max_tokens


def test_cohere_has_trial_rate_limit_interval():
    model = get_candidate_model("cohere")

    assert model.min_interval_s >= 3.2
    assert model.max_calls is None


def test_zai_has_conservative_timeout_and_interval():
    model = get_candidate_model("zai")

    assert model.timeout_s == 180.0
    assert model.min_interval_s == 5.0
    assert model.extra_body is None


def test_provider_name_is_case_insensitive():
    assert get_candidate_model("GROQ") == get_candidate_model("groq")


def test_unknown_provider_raises_error():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_candidate_model("unknown")


def test_list_candidate_models_returns_three_models():
    models = list_candidate_models()

    assert len(models) == 3
    assert {model.provider for model in models} == {
        "groq",
        "zai",
        "cohere",
    }
