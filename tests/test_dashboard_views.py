import json
from pathlib import Path

import pandas as pd

from dashboard.views import ranking_from_pairwise

PAIRWISE = (
    Path(__file__).parent
    / "fixtures"
    / "dashboard_results"
    / "pairwise"
    / "pairwise_fixture.json"
)


def comparison(qid, pair, winner, reversed_=False, status="success"):
    return {
        "question_id": qid,
        "pair": pair,
        "winner_model": winner,
        "reversed": reversed_,
        "status": status,
    }


def test_both_orders_are_counted_once():
    frame = pd.DataFrame(
        [
            comparison("q1", ["a", "b"], "a"),
            comparison("q1", ["a", "b"], "a", reversed_=True),
        ]
    )
    ranking = ranking_from_pairwise(frame).set_index("model")
    assert ranking.loc["a", "wins"] == 1 and ranking.loc["b", "losses"] == 1
    assert ranking.loc["a", "comparisons"] == 1


def test_contradictory_orders_become_inconsistent_tie():
    frame = pd.DataFrame(
        [
            comparison("q1", ["a", "b"], "a"),
            comparison("q1", ["a", "b"], "b", reversed_=True),
            comparison("q2", ["a", "b"], None),
            comparison("q3", ["a", "b"], "b", status="error"),
        ]
    )
    ranking = ranking_from_pairwise(frame).set_index("model")
    assert ranking.loc["a", "ties"] == 2
    assert ranking.loc["a", "inconsistent"] == 1
    assert ranking.loc["a", "points"] == 1.0


def test_fixture_ranking_order_and_empty_input():
    frame = pd.DataFrame(json.loads(PAIRWISE.read_text(encoding="utf-8")))
    ranking = ranking_from_pairwise(frame)
    assert list(ranking["model"]) == ["model_gamma", "model_alpha", "model_beta"]
    assert list(ranking["rank"]) == [1, 2, 3]
    assert ranking_from_pairwise(pd.DataFrame()).empty
