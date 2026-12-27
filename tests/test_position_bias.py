import json

import pytest

from src.reliability.position_bias import (
    compute_position_bias,
    load_pairwise,
    main,
    run,
    wilson_interval,
)
from src.reliability.run_dir import RunDirError


def record(
    qid, shown_a, shown_b, winner_position, *, reversed_, status="success", qtype="mc"
):
    winner_model = {"A": shown_a, "B": shown_b}.get(winner_position)
    return {
        "question_id": qid,
        "model_a": shown_a,
        "model_b": shown_b,
        "order": [shown_a, shown_b],
        "positions": {shown_a: "A", shown_b: "B"},
        "pair": sorted([shown_a, shown_b]),
        "reversed": reversed_,
        "winner_position": winner_position if status == "success" else None,
        "winner_model": winner_model if status == "success" else None,
        "winner": (winner_model or "tie") if status == "success" else None,
        "agrees": None,
        "question_type": qtype,
        "status": status,
    }


def both_orders(qid, m1, m2, first_winner_pos, second_winner_pos, **kw):
    """Paire jugée dans les deux ordres, avec le drapeau `agrees` comme pairwise.py."""
    normal = record(qid, m1, m2, first_winner_pos, reversed_=False, **kw)
    inverted = record(qid, m2, m1, second_winner_pos, reversed_=True, **kw)
    if normal["status"] == inverted["status"] == "success":
        agrees = normal["winner"] == inverted["winner"]
        normal["agrees"] = inverted["agrees"] = agrees
    return [normal, inverted]


def test_no_bias_consistent_judge():
    # Le juge préfère toujours alpha, quelle que soit sa position.
    records = []
    for i in range(10):
        records += both_orders(f"q{i}", "alpha", "beta", "A", "B")
    report = compute_position_bias(records)

    assert report["global"]["flip"]["rate"] == 0.0
    assert report["global"]["flip"]["n"] == 10
    assert report["global"]["position_a_win"]["rate"] == 0.5
    assert report["global"]["position_a_win"]["binom_p_vs_50"] == 1.0
    assert report["by_model"]["alpha"]["win_when_a"]["rate"] == 1.0
    assert report["by_model"]["alpha"]["win_when_b"]["rate"] == 1.0
    assert report["by_model"]["alpha"]["delta_a_minus_b"] == 0.0


def test_full_position_bias_judge_always_picks_a():
    records = []
    for i in range(10):
        records += both_orders(f"q{i}", "alpha", "beta", "A", "A")
    report = compute_position_bias(records)

    assert report["global"]["flip"]["rate"] == 1.0
    assert report["global"]["position_a_win"]["rate"] == 1.0
    assert report["global"]["position_a_win"]["binom_p_vs_50"] < 0.001
    assert report["by_model"]["beta"]["delta_a_minus_b"] == 1.0
    assert report["by_model_pair"]["alpha vs beta"]["flip"]["count"] == 10


def test_ties_are_counted_but_excluded_from_position_a_rate():
    records = both_orders("q1", "alpha", "beta", "tie", "tie")
    records += both_orders("q2", "alpha", "beta", "A", "B")
    report = compute_position_bias(records)

    a = report["global"]["position_a_win"]
    assert a["ties"] == 2 and a["tie_rate"] == 0.5
    assert a["n"] == 2 and a["rate"] == 0.5
    # Deux égalités = même verdict : pas d'inversion.
    assert report["global"]["flip"]["rate"] == 0.0


def test_failed_comparisons_are_excluded_and_counted():
    records = both_orders("q1", "alpha", "beta", "A", "B")
    records += both_orders("q2", "alpha", "beta", "A", None, status="error")
    report = compute_position_bias(records)

    assert report["summary"] == {
        "records_total": 4,
        "records_used": 2,
        "failed_excluded": 2,
    }
    assert report["global"]["flip"]["n"] == 1
    assert report["global"]["position_a_win"]["n"] == 2


def test_breakdown_by_question_type_and_model_pair():
    records = both_orders("q1", "alpha", "beta", "A", "A", qtype="open_ended")
    records += both_orders("q2", "alpha", "gamma", "A", "B", qtype="multiple_choice")
    report = compute_position_bias(records)

    assert report["by_question_type"]["open_ended"]["flip"]["rate"] == 1.0
    assert report["by_question_type"]["multiple_choice"]["flip"]["rate"] == 0.0
    assert set(report["by_model_pair"]) == {"alpha vs beta", "alpha vs gamma"}


def test_flip_falls_back_to_winners_when_agrees_flag_missing():
    records = both_orders("q1", "alpha", "beta", "A", "A")
    for r in records:
        r["agrees"] = None
    assert compute_position_bias(records)["global"]["flip"]["rate"] == 1.0


def test_empty_input():
    report = compute_position_bias([])
    assert report["global"]["flip"]["rate"] is None
    assert report["global"]["position_a_win"]["binom_p_vs_50"] is None


def test_wilson_interval():
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(
        0.7634, abs=1e-3
    )


def test_run_reads_run_dir_and_writes_report_inside_it(tmp_path):
    run_dir = tmp_path / "judge_runs" / "2026-12-17"
    folder = run_dir / "pairwise"
    folder.mkdir(parents=True)
    (folder / "pairwise_judge_subset.json").write_text(
        json.dumps(both_orders("q1", "alpha", "beta", "A", "B")), encoding="utf-8"
    )
    run(run_dir)
    saved = json.loads(
        (run_dir / "reports" / "position_bias.json").read_text(encoding="utf-8")
    )
    assert saved["global"]["comparisons"] == 2
    assert len(load_pairwise(folder)) == 2


def test_run_defaults_to_latest_run(tmp_path, monkeypatch):
    run_dir = tmp_path / "results" / "judge_runs" / "r1"
    (run_dir / "pairwise").mkdir(parents=True)
    (run_dir / "pairwise" / "p.json").write_text(
        json.dumps(both_orders("q1", "alpha", "beta", "A", "A")), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    assert main([]) == 0
    assert (run_dir / "reports" / "position_bias.json").is_file()


def test_missing_pairwise_folder_is_a_clear_error(tmp_path, capsys):
    run_dir = tmp_path / "r1"
    run_dir.mkdir()
    with pytest.raises(RunDirError, match="pairwise"):
        run(run_dir)
    assert main(["--run-dir", str(run_dir)]) == 1
    assert "pairwise" in capsys.readouterr().err
    assert not (run_dir / "reports").exists()


def test_explicit_paths_still_supported(tmp_path):
    folder = tmp_path / "pairwise"
    folder.mkdir()
    (folder / "a.json").write_text(
        json.dumps(both_orders("q1", "alpha", "beta", "A", "B")), encoding="utf-8"
    )
    out = tmp_path / "out.json"
    run(pairwise=folder, output_path=out)
    assert json.loads(out.read_text(encoding="utf-8"))["global"]["comparisons"] == 2
