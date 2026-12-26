import json

import pytest

from src.judge.evaluator import SCORE_KEYS
from src.reliability.human_agreement import (
    TARGETS,
    agreement_metrics,
    compute_agreement,
    join_ratings,
    load_judge_evaluations,
    main,
    overall_mismatches,
    report_rows,
    run,
)
from src.reliability.run_dir import RunDirError


def judge(qid, model, scores, status="success"):
    record = {"question_id": qid, "model": model, "status": status}
    record.update(dict(zip(SCORE_KEYS, scores, strict=True)))
    return record


def human(qid, model, scores, scorer="alice"):
    record = judge(qid, model, scores)
    del record["status"]
    record["scorer"] = scorer
    return record


# --- métriques sur des cas vérifiés à la main ---------------------------------


def test_perfect_agreement():
    m = agreement_metrics([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert m["n"] == 5
    assert m["spearman"] == 1.0
    assert m["kappa_quadratic"] == 1.0
    assert m["mae"] == 0.0
    assert m["flags"] == []


def test_moderate_agreement_hand_checked():
    # Écarts de 1 sur deux éléments : MAE = 2/5 = 0.4.
    m = agreement_metrics([1, 2, 3, 4, 5], [1, 3, 3, 5, 5])
    assert m["mae"] == 0.4
    # Spearman entre [1,2,3,4,5] et [1,3,3,5,5] (rangs moyens) = 0.9487.
    assert m["spearman"] == pytest.approx(0.9487, abs=1e-4)
    # Kappa quadratique calculé à la main : 1 - 2/24.4 ≈ 0.918... (sur labels 1-5).
    assert 0.85 < m["kappa_quadratic"] < 0.95


def test_null_and_negative_agreement():
    reverse = agreement_metrics([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
    assert reverse["spearman"] == -1.0
    assert reverse["kappa_quadratic"] < 0
    assert reverse["mae"] == pytest.approx(2.4)

    # Somme des d² = 1+9+0+9+1 = 20 -> rho = 1 - 6*20/(5*24) = 0.
    null = agreement_metrics([1, 2, 3, 4, 5], [2, 5, 3, 1, 4])
    assert null["spearman"] == 0.0


def test_degenerate_inputs_return_documented_nulls():
    empty = agreement_metrics([], [])
    assert empty["flags"] == ["no_pairs"] and empty["mae"] is None

    single = agreement_metrics([3], [4])
    assert single["flags"] == ["insufficient_data"]
    assert single["mae"] == 1.0 and single["spearman"] is None

    constant = agreement_metrics([4, 4, 4], [3, 4, 5])
    assert "constant_human" in constant["flags"]
    assert constant["spearman"] is None
    assert constant["kappa_quadratic"] is not None  # le juge varie : kappa défini

    both_same = agreement_metrics([5, 5, 5], [5, 5, 5])
    assert both_same["kappa_quadratic"] == 1.0
    assert both_same["spearman"] is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        agreement_metrics([1, 2], [1])


# --- jointure ----------------------------------------------------------------


def test_join_averages_raters_and_ignores_failed_judge_records():
    humans = [
        human("q1", "a", [5, 5, 5, 5, 5], "alice"),
        human("q1", "a", [3, 3, 3, 3, 3], "bob"),
        human("q2", "a", [2, 2, 2, 2, 2]),
        human("q3", "a", [1, 1, 1, 1, 1]),
    ]
    judges = [
        judge("q1", "a", [4, 4, 4, 4, 4]),
        judge("q2", "a", [None] * 5, status="error"),
        judge("q3", "a", [2, 2, 2, 2, 2]),
        judge("q9", "a", [2, 2, 2, 2, 2]),
    ]
    pairs, summary = join_ratings(humans, judges)

    assert [(p["question_id"], p["model"]) for p in pairs] == [("q1", "a"), ("q3", "a")]
    assert pairs[0]["human_accuracy"] == 4.0
    assert pairs[0]["n_human_ratings"] == 2
    assert summary["paired_items"] == 2
    assert summary["human_only"] == [["q2", "a"]]
    assert summary["scorers"] == ["alice", "bob"]


def test_compute_agreement_reports_global_and_per_model_with_counts():
    humans, judges = [], []
    for i, score in enumerate([1, 2, 3, 4, 5]):
        for model in ("alpha", "beta"):
            humans.append(human(f"q{i}", model, [score] * 5))
            judges.append(judge(f"q{i}", model, [score] * 5))
    report = compute_agreement(humans, judges)

    assert set(report["global"]) == set(TARGETS)
    assert report["global"]["overall_score"]["n"] == 10
    assert report["per_model"]["alpha"]["accuracy"]["n"] == 5
    assert report["per_model"]["beta"]["overall_score"]["spearman"] == 1.0
    assert len(report_rows(report)) == len(TARGETS) * 3


def write_inputs(tmp_path, humans, judges):
    human_path = tmp_path / "human.json"
    human_path.write_text(json.dumps(humans), encoding="utf-8")
    run_dir = tmp_path / "judge_runs" / "r1"
    (run_dir / "evaluations").mkdir(parents=True)
    (run_dir / "evaluations" / "evaluations_judge_subset.json").write_text(
        json.dumps(judges), encoding="utf-8"
    )
    return human_path, run_dir


def test_run_writes_json_and_csv_inside_run_dir(tmp_path):
    humans = [human(f"q{i}", "m", [i % 5 + 1] * 5) for i in range(6)]
    judges = [judge(f"q{i}", "m", [(i + 1) % 5 + 1] * 5) for i in range(6)]
    human_path, run_dir = write_inputs(tmp_path, humans, judges)

    report = run(run_dir, human_path=human_path)

    out = run_dir / "reports" / "human_agreement.json"
    assert out.exists() and out.with_suffix(".csv").exists()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["summary"]["paired_items"] == 6 == report["global"]["accuracy"]["n"]
    assert load_judge_evaluations(run_dir / "evaluations") == judges


def test_missing_inputs_are_clear_errors(tmp_path, capsys):
    human_path, run_dir = write_inputs(tmp_path, [], [])
    with pytest.raises(FileNotFoundError, match="notes humaines"):
        run(run_dir, human_path=tmp_path / "absent.json")
    empty_run = tmp_path / "judge_runs" / "r2"
    empty_run.mkdir()
    with pytest.raises(RunDirError, match="evaluations"):
        run(empty_run, human_path=human_path)
    assert main(["--run-dir", str(empty_run), "--human", str(human_path)]) == 1
    assert "evaluations" in capsys.readouterr().err


def test_stored_overall_score_is_checked_against_recomputed_mean():
    good = judge("q1", "m", [4, 4, 4, 4, 4])
    good["overall_score"] = 4.0
    bad = judge("q2", "m", [5, 5, 5, 5, 5])
    bad["overall_score"] = 3.0
    assert overall_mismatches([good, bad]) == [
        {"question_id": "q2", "model": "m", "stored": 3.0, "recomputed": 5.0}
    ]
    report = compute_agreement([], [good, bad])
    assert len(report["summary"]["judge_overall_mismatches"]) == 1
