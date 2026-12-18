from types import SimpleNamespace

import pytest

from src.judge.client import LiteLLMJudgeClient


def make_response(content: str, prompt_tokens: int = 10, completion_tokens: int = 5):
    """Fabrique une fausse réponse au format attendu par le client."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class RecordingCompletion:
    """Faux completion callable : enregistre les paramètres reçus."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_complete_returns_text_content() -> None:
    fake = RecordingCompletion(make_response("Réponse du juge."))
    client = LiteLLMJudgeClient(model="judge-test", completion_fn=fake)

    result = client.complete("Prompt de test")

    assert result == "Réponse du juge."


def test_complete_forwards_generation_params() -> None:
    fake = RecordingCompletion(make_response("ok"))
    client = LiteLLMJudgeClient(
        model="judge-test", completion_fn=fake, timeout=30, num_retries=1
    )

    client.complete("Prompt de test", temperature=0.2, max_tokens=256)

    call = fake.calls[0]
    assert call["model"] == "judge-test"
    assert call["messages"] == [{"role": "user", "content": "Prompt de test"}]
    assert call["temperature"] == 0.2
    assert call["max_tokens"] == 256
    assert call["timeout"] == 30
    assert call["num_retries"] == 1


def test_missing_judge_model_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JUDGE_MODEL", raising=False)

    with pytest.raises(ValueError, match="JUDGE_MODEL"):
        LiteLLMJudgeClient(completion_fn=RecordingCompletion(make_response("ok")))


def test_last_usage_is_recorded() -> None:
    fake = RecordingCompletion(make_response("ok", prompt_tokens=12, completion_tokens=8))
    client = LiteLLMJudgeClient(model="judge-test", completion_fn=fake)

    client.complete("Prompt de test", temperature=0.0, max_tokens=64)

    assert client.last_usage == {
        "input_tokens": 12,
        "output_tokens": 8,
        "total_tokens": 20,
    }


def test_optional_judge_env_flags_are_absent_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JUDGE_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("JUDGE_JSON_MODE", raising=False)
    fake = RecordingCompletion(make_response("ok"))
    client = LiteLLMJudgeClient(model="judge-test", completion_fn=fake)

    client.complete("Prompt de test", temperature=0.0, max_tokens=64)

    assert "reasoning_effort" not in fake.calls[0]
    assert "response_format" not in fake.calls[0]


def test_optional_judge_env_flags_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JUDGE_REASONING_EFFORT", "none")
    monkeypatch.setenv("JUDGE_JSON_MODE", "1")
    fake = RecordingCompletion(make_response("ok"))
    client = LiteLLMJudgeClient(model="judge-test", completion_fn=fake)

    client.complete("Prompt de test", temperature=0.0, max_tokens=64)

    assert fake.calls[0]["reasoning_effort"] == "none"
    assert fake.calls[0]["response_format"] == {"type": "json_object"}
