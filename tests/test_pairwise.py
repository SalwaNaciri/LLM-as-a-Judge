import json
from pathlib import Path

import pytest

from src.judge.evaluator import JudgeClient, JudgeResponseError
from src.judge.pairwise import parse_pairwise_output, rank_models, run_pairwise

ANSWERS = {
    "model_alpha": "réponse alpha",
    "model_beta": "réponse beta",
    "model_gamma": "réponse gamma",
}
MODELS = list(ANSWERS)

CHAMPION = "UNIQUE_CHAMPION_TOKEN_XYZ"
BRAIN_ANSWERS = {
    "model_alpha": f"{CHAMPION} réponse alpha",
    "model_beta": "réponse beta",
}

BENCHMARK_FIXTURE = Path(__file__).parent / "fixtures" / "benchmark_sample.json"


class PositionJudge(JudgeClient):
    """Faux juge qui choisit toujours la réponse présentée en position donnée."""

    def __init__(self, winner: str = "A"):
        self.winner = winner
        self.calls = 0

    def complete(self, prompt, **params):
        self.calls += 1
        return json.dumps({"winner": self.winner, "justification": "Choix de test."})


class ContentJudge(JudgeClient):
    """Faux juge indépendant de la position : gagne la réponse contenant le jeton."""

    def __init__(self, champion: str = CHAMPION, tie: bool = False):
        self.champion = champion
        self.tie = tie
        self.calls = 0
        self.prompts = []

    def complete(self, prompt, **params):
        self.calls += 1
        self.prompts.append(prompt)
        if self.tie:
            return json.dumps({"winner": "tie", "justification": "Égalité."})
        start_a = prompt.find("<answer_a>\n")
        start_b = prompt.find("<answer_b>\n")
        champion_index = prompt.find(self.champion)
        winner = "A" if start_a < champion_index < start_b else "B"
        return json.dumps({"winner": winner, "justification": "Choix de test."})


class FailingJudge(JudgeClient):
    """Faux juge dont chaque appel échoue."""

    def complete(self, prompt, **params):
        raise RuntimeError("API indisponible")


class SequenceJudge(JudgeClient):
    """Faux juge qui rejoue une séquence de sorties ou d'exceptions."""

    def __init__(self, outputs):
        self.outputs = list(outputs)

    def complete(self, prompt, **params):
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def model_at_position(positions: dict[str, str], position: str) -> str:
    """Retrouve le modèle affiché à la position A ou B."""
    return next(model for model, pos in positions.items() if pos == position)


def schedule(results):
    """Résumé de l'ordre affiché, pour comparer deux exécutions."""
    return [item["positions"] for item in results]


def test_invalid_winner_is_rejected() -> None:
    raw = json.dumps({"winner": "C", "justification": "Choix invalide."})

    with pytest.raises(JudgeResponseError):
        parse_pairwise_output(raw)


def test_position_inversion_is_recorded(tmp_path: Path) -> None:
    judge = PositionJudge(winner="A")

    results = run_pairwise(
        "Question ?",
        "Référence",
        ANSWERS,
        MODELS,
        judge,
        question_id="q001",
        seed=42,
        include_reversed=True,
        output_path=tmp_path / "pairwise.json",
    )

    assert len(results) == 6
    assert all(item["prompt_version"] == "judge-pairwise-v2" for item in results)
    for direct, inverted in zip(results[::2], results[1::2]):
        assert direct["pair"] == inverted["pair"]
        assert direct["reversed"] is False
        assert inverted["reversed"] is True
        # L'ordre inversé échange bien les deux positions.
        for model in direct["positions"]:
            assert direct["positions"][model] != inverted["positions"][model]
        # Le juge choisit toujours A : le gagnant est donc le modèle affiché en A.
        assert direct["winner_model"] == model_at_position(direct["positions"], "A")
        assert inverted["winner_model"] == model_at_position(inverted["positions"], "A")
        assert direct["winner_model"] != inverted["winner_model"]


def test_order_is_stable_per_question_and_differs_between_questions(tmp_path: Path) -> None:
    judge = PositionJudge()
    output_path = tmp_path / "pairwise.json"

    q001_first = run_pairwise(
        "Question ?",
        "Référence",
        ANSWERS,
        MODELS,
        judge,
        question_id="q001",
        seed=42,
        output_path=output_path,
    )
    q001_second = run_pairwise(
        "Question ?",
        "Référence",
        ANSWERS,
        MODELS,
        judge,
        question_id="q001",
        seed=42,
        output_path=output_path,
    )
    q002 = run_pairwise(
        "Question ?",
        "Référence",
        ANSWERS,
        MODELS,
        judge,
        question_id="q002",
        seed=42,
        output_path=output_path,
    )

    assert schedule(q001_first) == schedule(q001_second)
    assert schedule(q001_first) != schedule(q002)


def test_rank_models_by_wins_losses_ties() -> None:
    comparisons = [
        {
            "status": "success",
            "pair": ["model_alpha", "model_beta"],
            "positions": {"model_alpha": "A", "model_beta": "B"},
            "winner_position": "A",
            "winner_model": "model_alpha",
        },
        {
            "status": "success",
            "pair": ["model_alpha", "model_gamma"],
            "positions": {"model_alpha": "B", "model_gamma": "A"},
            "winner_position": "tie",
            "winner_model": None,
        },
        {
            "status": "success",
            "pair": ["model_beta", "model_gamma"],
            "positions": {"model_beta": "A", "model_gamma": "B"},
            "winner_position": "B",
            "winner_model": "model_gamma",
        },
        {
            "status": "error",
            "pair": ["model_alpha", "model_beta"],
            "positions": {"model_alpha": "A", "model_beta": "B"},
            "winner_position": None,
            "winner_model": None,
        },
    ]

    ranking = rank_models(comparisons, MODELS)

    assert [row["model"] for row in ranking] == ["model_alpha", "model_gamma", "model_beta"]
    assert ranking[0] == {
        "model": "model_alpha",
        "wins": 1,
        "losses": 0,
        "ties": 1,
        "comparisons": 2,
        "points": 1.5,
        "rank": 1,
    }
    assert ranking[1]["points"] == 1.5
    assert ranking[2]["wins"] == 0
    assert ranking[2]["losses"] == 2
    assert ranking[2]["rank"] == 3


def test_reversed_run_is_on_by_default(tmp_path: Path) -> None:
    judge = PositionJudge()

    results = run_pairwise(
        "Question ?",
        "Référence",
        ANSWERS,
        MODELS,
        judge,
        question_id="q001",
        output_path=tmp_path / "pairwise.json",
    )

    # 3 pairs x (normal + reversed) = 6 records, without passing include_reversed.
    assert len(results) == 6
    by_pair: dict[tuple[str, str], list[bool]] = {}
    for result in results:
        by_pair.setdefault(tuple(sorted(result["pair"])), []).append(result["reversed"])
    assert len(by_pair) == 3
    assert all(sorted(flags) == [False, True] for flags in by_pair.values())


def test_pairwise_file_contains_expected_fields(tmp_path: Path) -> None:
    output_path = tmp_path / "pairwise.json"
    judge = ContentJudge()

    run_pairwise(
        question="Question ?",
        reference_answer="Référence",
        answers=BRAIN_ANSWERS,
        models=list(BRAIN_ANSWERS),
        client=judge,
        question_id="q001",
        output_path=output_path,
    )

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert len(saved) == 2

    expected = {
        "question_id",
        "model_a",
        "model_b",
        "order",
        "winner",
        "reversed",
        "prompt_version",
        "judge_params",
        "attempts",
        "status",
        "error",
        "language",
        "question_type",
        "agrees",
    }
    for record in saved:
        assert expected <= set(record)
        assert record["question_id"] == "q001"
        assert record["prompt_version"] == "judge-pairwise-v2"
        assert record["order"] == [record["model_a"], record["model_b"]]


def test_agrees_true_when_same_model_wins_both_orders(tmp_path: Path) -> None:
    judge = ContentJudge()  # champion = model_alpha, independent of position

    results = run_pairwise(
        "Question ?",
        "Référence",
        BRAIN_ANSWERS,
        list(BRAIN_ANSWERS),
        judge,
        question_id="q001",
        output_path=tmp_path / "pairwise.json",
    )

    assert all(result["winner"] == "model_alpha" for result in results)
    assert all(result["agrees"] is True for result in results)


def test_agrees_true_when_both_orders_are_tie(tmp_path: Path) -> None:
    judge = ContentJudge(tie=True)

    results = run_pairwise(
        "Question ?",
        "Référence",
        BRAIN_ANSWERS,
        list(BRAIN_ANSWERS),
        judge,
        question_id="q001",
        output_path=tmp_path / "pairwise.json",
    )

    assert all(result["winner"] == "tie" for result in results)
    assert all(result["agrees"] is True for result in results)


def test_agrees_false_when_position_bias_flips_winner(tmp_path: Path) -> None:
    judge = PositionJudge(winner="A")

    results = run_pairwise(
        "Question ?",
        "Référence",
        BRAIN_ANSWERS,
        list(BRAIN_ANSWERS),
        judge,
        question_id="q001",
        output_path=tmp_path / "pairwise.json",
    )

    normal = next(result for result in results if not result["reversed"])
    inverted = next(result for result in results if result["reversed"])
    assert normal["winner"] != inverted["winner"]
    assert all(result["agrees"] is False for result in results)


def test_agrees_null_when_one_order_failed(tmp_path: Path) -> None:
    valid = json.dumps({"winner": "A", "justification": "ok"})
    judge = SequenceJudge([valid, RuntimeError("boom")])

    results = run_pairwise(
        "Question ?",
        "Référence",
        BRAIN_ANSWERS,
        list(BRAIN_ANSWERS),
        judge,
        question_id="q001",
        output_path=tmp_path / "pairwise.json",
    )

    assert sorted(result["status"] for result in results) == ["error", "success"]
    assert all(result["agrees"] is None for result in results)


def test_failed_run_is_saved_with_error(tmp_path: Path) -> None:
    output_path = tmp_path / "pairwise.json"
    judge = FailingJudge()

    results = run_pairwise(
        "Question ?",
        "Référence",
        BRAIN_ANSWERS,
        list(BRAIN_ANSWERS),
        judge,
        question_id="q001",
        output_path=output_path,
    )

    assert len(results) == 2
    assert all(result["status"] == "error" for result in results)
    assert all(result["error"] and "API indisponible" in result["error"] for result in results)
    assert all(result["agrees"] is None for result in results)

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert all(record["status"] == "error" for record in saved)


def test_pairwise_accepts_benchmark_questions_and_multiple_choice(tmp_path: Path) -> None:
    judge = ContentJudge()

    results = run_pairwise(
        questions=BENCHMARK_FIXTURE,
        answers=BRAIN_ANSWERS,
        models=list(BRAIN_ANSWERS),
        client=judge,
        question_id="q121",
        output_path=tmp_path / "pairwise.json",
    )

    assert all(result["language"] == "fr" for result in results)
    assert all(result["question_type"] == "multiple_choice" for result in results)
    assert all("### Options" in prompt for prompt in judge.prompts)
    assert all("Option correcte : A." in prompt for prompt in judge.prompts)


def test_run_pairwise_accepts_runner_llmresponse_records(tmp_path: Path) -> None:
    judge = ContentJudge()
    records = [
        {
            "question_id": "q001",
            "model": "model_alpha",
            "content": f"{CHAMPION} réponse alpha",
            "latency_seconds": 1.0,
            "prompt_tokens": 10,
            "completion_tokens": 20,
        },
        {
            "question_id": "q001",
            "model": "model_beta",
            "content": "réponse beta",
            "latency_seconds": 1.0,
            "prompt_tokens": 10,
            "completion_tokens": 20,
        },
        {
            "question_id": "q001",
            "model": "model_gamma",
            "response": "réponse gamma",
            "status": "timeout",
        },
    ]

    results = run_pairwise(
        "Question ?",
        "Référence",
        answers=records,
        client=judge,
        question_id="q001",
        output_path=tmp_path / "pairwise.json",
    )

    # models is derived from the successful records only; model_gamma (timeout) is ignored.
    assert len(results) == 2
    assert {model for item in results for model in item["pair"]} == {
        "model_alpha",
        "model_beta",
    }
    assert all(item["status"] == "success" for item in results)
    assert all(item["winner"] == "model_alpha" for item in results)


def test_default_output_path_uses_questions_stem(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    judge = ContentJudge()

    run_pairwise(
        questions=BENCHMARK_FIXTURE,
        answers=BRAIN_ANSWERS,
        models=list(BRAIN_ANSWERS),
        client=judge,
        question_id="q121",
    )

    expected = tmp_path / "results" / "pairwise" / "pairwise_benchmark_sample.json"
    assert expected.exists()
