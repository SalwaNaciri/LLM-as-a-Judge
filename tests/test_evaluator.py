import json
from pathlib import Path

import pytest

from src.judge.evaluator import (
    SCORE_KEYS,
    JudgeClient,
    JudgeConfig,
    JudgeResponseError,
    _questions_by_id,
    evaluate_answer,
    evaluate_file,
    normalize_response_record,
    parse_judge_output,
)

FIXTURES = Path(__file__).parent / "fixtures"
BENCHMARK_FIXTURE = FIXTURES / "benchmark_sample.json"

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
        self.prompts = []

    def complete(self, prompt, **params):
        self.calls += 1
        self.received_params.append(params)
        self.prompts.append(prompt)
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
    assert result["prompt_version"] == "judge-scoring-v2"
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


def test_questions_by_id_accepts_benchmark_wrapper() -> None:
    questions = _questions_by_id(BENCHMARK_FIXTURE)

    assert set(questions) == {"q001", "q121"}
    assert questions["q001"]["language"] == "en"
    assert questions["q001"]["question_type"] == "open_ended"
    assert questions["q121"]["language"] == "fr"
    assert questions["q121"]["question_type"] == "multiple_choice"
    assert len(questions["q121"]["choices"]) == 4
    assert questions["q121"]["correct_choice_index"] == 0


def test_questions_by_id_accepts_legacy_list() -> None:
    questions = _questions_by_id(FIXTURES / "sample_questions.json")

    assert set(questions) == {"q001", "q002"}
    assert questions["q001"]["question"]
    assert questions["q001"]["reference_answer"]


def test_questions_by_id_prefers_id_over_question_id() -> None:
    questions = _questions_by_id(
        [{"id": "legacy", "question_id": "new", "question": "Q", "reference_answer": "R"}]
    )

    assert list(questions) == ["legacy"]


def test_questions_by_id_requires_identifier() -> None:
    with pytest.raises(KeyError):
        _questions_by_id([{"question": "Q", "reference_answer": "R"}])


def test_optional_fields_are_carried_into_output(tmp_path: Path) -> None:
    responses = [
        {"question_id": "q121", "model": "model_alpha", "response": "Option 1", "status": "success"}
    ]
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses), encoding="utf-8")

    judge = FakeJudge([evaluation_json()])
    evaluations = evaluate_file(
        responses_path,
        BENCHMARK_FIXTURE,
        judge,
        output_path=tmp_path / "evaluations.json",
    )

    assert evaluations[0]["language"] == "fr"
    assert evaluations[0]["question_type"] == "multiple_choice"
    assert evaluations[0]["status"] == "success"


def test_missing_reference_answer_returns_clean_error(tmp_path: Path) -> None:
    questions = [
        {
            "id": "q_noref",
            "question": "Question sans référence",
            "language": "en",
            "question_type": "open_ended",
        }
    ]
    responses = [
        {"question_id": "q_noref", "model": "model_alpha", "response": "Réponse", "status": "success"}
    ]
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses), encoding="utf-8")

    judge = FakeJudge([])
    evaluations = evaluate_file(
        responses_path,
        questions,
        judge,
        output_path=tmp_path / "evaluations.json",
    )

    assert judge.calls == 0
    assert evaluations[0]["status"] == "error"
    assert "reference_answer" in evaluations[0]["error"]
    assert evaluations[0]["language"] == "en"
    assert evaluations[0]["overall_score"] is None


def test_evaluate_file_with_bilingual_benchmark(tmp_path: Path) -> None:
    responses = [
        {
            "question_id": "q001",
            "model": "model_alpha",
            "response": "RAM is volatile, storage is persistent.",
            "status": "success",
        },
        {
            "question_id": "q121",
            "model": "model_alpha",
            "response": "Option 1",
            "status": "success",
        },
    ]
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses), encoding="utf-8")
    output_path = tmp_path / "evaluations.json"

    judge = FakeJudge([evaluation_json(), evaluation_json()])
    evaluations = evaluate_file(
        responses_path,
        BENCHMARK_FIXTURE,
        judge,
        output_path=output_path,
    )

    assert judge.calls == 2
    assert len(evaluations) == 2

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(saved) == 2
    assert [item["question_id"] for item in saved] == ["q001", "q121"]
    assert [item["language"] for item in saved] == ["en", "fr"]
    assert [item["question_type"] for item in saved] == ["open_ended", "multiple_choice"]
    assert all(item["status"] == "success" for item in saved)
    assert all(item["overall_score"] == 4.2 for item in saved)

    # The prompts built from the fixture reflect language and multiple-choice data.
    assert "Rédige la justification en anglais." in judge.prompts[0]
    assert "Rédige la justification en français." in judge.prompts[1]
    assert "### Options" not in judge.prompts[0]
    assert "Option correcte : A." in judge.prompts[1]


def test_normalize_response_record_maps_llmresponse_fields() -> None:
    normalized = normalize_response_record(
        {
            "question_id": "q001",
            "model": "model_alpha",
            "content": "RAM is volatile.",
            "latency_seconds": 1.5,
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "cost_usd": 0.1,
        }
    )

    assert normalized["response"] == "RAM is volatile."
    assert normalized["latency_s"] == 1.5
    assert normalized["input_tokens"] == 3
    assert normalized["output_tokens"] == 4
    assert normalized["status"] == "success"


def test_runner_contract_format_is_still_evaluated(tmp_path: Path) -> None:
    responses = [
        {
            "question_id": "q001",
            "model": "model_alpha",
            "response": "RAM is volatile.",
            "latency_s": 1.2,
            "input_tokens": 12,
            "output_tokens": 24,
            "cost_usd": 0.0001,
            "status": "success",
        }
    ]
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses), encoding="utf-8")

    judge = FakeJudge([evaluation_json()])
    evaluations = evaluate_file(
        responses_path,
        FIXTURES / "sample_questions.json",
        judge,
        output_path=tmp_path / "evaluations.json",
    )

    assert judge.calls == 1
    assert evaluations[0]["status"] == "success"
    assert evaluations[0]["question_id"] == "q001"


def test_llmresponse_style_record_is_evaluated(tmp_path: Path) -> None:
    responses = [
        {
            "question_id": "q001",
            "model": "model_alpha",
            "content": "RAM is volatile.",
            "latency_seconds": 1.2,
            "prompt_tokens": 12,
            "completion_tokens": 24,
            "cost_usd": 0.0001,
        }
    ]
    responses_path = tmp_path / "responses.json"
    responses_path.write_text(json.dumps(responses), encoding="utf-8")

    judge = FakeJudge([evaluation_json()])
    evaluations = evaluate_file(
        responses_path,
        FIXTURES / "sample_questions.json",
        judge,
        output_path=tmp_path / "evaluations.json",
    )

    assert judge.calls == 1
    assert evaluations[0]["status"] == "success"
    assert evaluations[0]["question_id"] == "q001"


def test_missing_status_empty_content_skipped_and_missing_id_is_error(
    tmp_path: Path,
) -> None:
    responses = [
        {"question_id": "q001", "model": "empty_model", "content": "   "},
        {"model": "no_id_model", "response": "RAM is volatile."},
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
    assert [item["status"] for item in evaluations] == ["skipped", "error"]
    assert "status" in evaluations[0]["error"]
    assert "question_id" in evaluations[1]["error"]
    assert evaluations[1]["attempts"] == 0
    assert all(item["overall_score"] is None for item in evaluations)
