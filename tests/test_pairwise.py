import json

import pytest

from src.judge.evaluator import JudgeClient, JudgeResponseError
from src.judge.pairwise import parse_pairwise_output, rank_models, run_pairwise

ANSWERS = {
    "model_alpha": "réponse alpha",
    "model_beta": "réponse beta",
    "model_gamma": "réponse gamma",
}
MODELS = list(ANSWERS)


class PositionJudge(JudgeClient):
    """Faux juge qui choisit toujours la réponse présentée en position donnée."""

    def __init__(self, winner: str = "A"):
        self.winner = winner
        self.calls = 0

    def complete(self, prompt, **params):
        self.calls += 1
        return json.dumps({"winner": self.winner, "justification": "Choix de test."})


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


def test_position_inversion_is_recorded() -> None:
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


def test_order_is_stable_per_question_and_differs_between_questions() -> None:
    judge = PositionJudge()

    q001_first = run_pairwise(
        "Question ?", "Référence", ANSWERS, MODELS, judge, question_id="q001", seed=42
    )
    q001_second = run_pairwise(
        "Question ?", "Référence", ANSWERS, MODELS, judge, question_id="q001", seed=42
    )
    q002 = run_pairwise(
        "Question ?", "Référence", ANSWERS, MODELS, judge, question_id="q002", seed=42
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
