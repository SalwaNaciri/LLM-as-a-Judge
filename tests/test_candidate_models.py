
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
    ("provider", "expected_model", "expected_key"),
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
def test_candidate_model_configuration(provider, expected_model, expected_key):
    model = get_candidate_model(provider)

    assert model.model_id == expected_model
    assert model.api_key_env == expected_key
    if provider == "gemini":
      assert model.temperature is None
    else:
      assert model.temperature == 0.0
      assert model.max_tokens == 1024


def test_provider_name_is_case_insensitive():
    assert get_candidate_model("SAMBANOVA") == get_candidate_model("sambanova")


def test_unknown_provider_raises_error():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_candidate_model("unknown")


def test_list_candidate_models_returns_three_models():
    models = list_candidate_models()

    assert len(models) == 3
    assert {model.provider for model in models} == {
        "sambanova",
        "groq",
        "gemini",
    }
