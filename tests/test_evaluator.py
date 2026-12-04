import json
from pathlib import Path

import pytest

from src.judge.evaluator import (
    SCORE_KEYS,
    JudgeClient,
    JudgeConfig,
    JudgeResponseError,
    evaluate_answer,
    evaluate_file,
    parse_judge_output,
)

FIXTURES = Path(__file__).parent / "fixtures"

VALID_EVALUATION = {
    "accuracy": 5,
    "relevance": 4,
    "completeness": 5,
    "clarity": 3,
    "instruction_following": 4,
    "justification": "Réponse correcte et bien argumentée.",
}


def evaluation_json(**overrides) -> str:
    """Construit une sortie JSON de juge valide, avec surcharges éventuelles."""
    payload = dict(VALID_EVALUATION)
    payload.update(overrides)
    return json.dumps(payload)


class FakeJudge(JudgeClient):
    """Faux juge : rejoue une liste de sorties sans aucun appel API."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.received_params = []

    def complete(self, prompt, **params):
        self.calls += 1
        self.received_params.append(params)
        if not self.outputs:
            raise AssertionError("appel au juge inattendu")
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def test_valid_json_returns_success() -> None:
    judge = FakeJudge([evaluation_json()])

    result = evaluate_answer("Question ?", "Référence", "Candidate", judge, question_id="q001", model="m")

    assert result["status"] == "success"
    assert result["attempts"] == 1
    assert result["question_id"] == "q001"
    assert result["model"] == "m"
    assert result["prompt_version"] == "judge-scoring-v1"
    assert result["judge_version"] == "judge-v1"
    assert result["error"] is None
    assert judge.calls == 1


def test_overall_score_is_mean_of_five_scores() -> None:
    judge = FakeJudge([evaluation_json()])

    result = evaluate_answer("Question ?", "Référence", "Candidate", judge, question_id="q001", model="m")

    # (5 + 4 + 5 + 3 + 4) / 5 = 4.2
    assert result["overall_score"] == 4.2


def test_invalid_json_then_retry_succeeds() -> None:
    judge = FakeJudge(["ceci n'est pas du JSON", evaluation_json()])

    result = evaluate_answer("Question ?", "Référence", "Candidate", judge, question_id="q001", model="m")

    assert result["status"] == "success"
    assert result["attempts"] == 2
    assert judge.calls == 2


def test_failure_after_three_attempts() -> None:
    judge = FakeJudge(["JSON invalide"] * 3)

    result = evaluate_answer("Question ?", "Référence", "Candidate", judge, question_id="q001", model="m")

    assert result["status"] == "error"
    assert result["attempts"] == 3
    assert judge.calls == 3
    assert result["error"]
    assert "json" in result["error"].lower()
    assert all(result[key] is None for key in SCORE_KEYS)
    assert result["overall_score"] is None


def test_score_out_of_range_is_rejected() -> None:
    judge = FakeJudge([evaluation_json(accuracy=6)] * 3)

    result = evaluate_answer("Question ?", "Référence", "Candidate", judge, question_id="q001", model="m")

    assert result["status"] == "error"
    assert result["attempts"] == 3
    assert "hors bornes" in result["error"]


@pytest.mark.parametrize("invalid_score", [True, False, 4.0, 4.5])
def test_boolean_or_decimal_score_is_rejected(invalid_score) -> None:
    with pytest.raises(JudgeResponseError):
        parse_judge_output(evaluation_json(accuracy=invalid_score))


def test_skipped_responses_are_not_sent_to_judge(tmp_path: Path) -> None:
    responses = [
        {"question_id": "q001", "model": "model_alpha", "response": "texte", "status": "timeout"},
        {"question_id": "q001", "model": "model_beta", "response": "   ", "status": "success"},
    ]
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses), encoding="utf-8")

    judge = FakeJudge([])
    evaluations = evaluate_file(
        responses_path,
        FIXTURES / "sample_questions.json",
        judge,
        output_path=tmp_path / "evaluations.json",
    )

    assert judge.calls == 0
    assert [item["status"] for item in evaluations] == ["skipped", "skipped"]
    assert "status" in evaluations[0]["error"]
    assert "vide" in evaluations[1]["error"]
    assert all(item["overall_score"] is None for item in evaluations)


def test_generation_params_are_forwarded_and_recorded() -> None:
    judge = FakeJudge([evaluation_json()])
    config = JudgeConfig(model="judge-x", temperature=0.1, max_tokens=256)

    result = evaluate_answer(
        "Question ?",
        "Référence",
        "Candidate",
        judge,
        question_id="q001",
        model="m",
        config=config,
    )

    assert judge.received_params == [{"temperature": 0.1, "max_tokens": 256}]
    assert result["judge_params"]["temperature"] == 0.1
    assert result["judge_params"]["max_tokens"] == 256
    assert result["judge_params"]["model"] == "judge-x"
