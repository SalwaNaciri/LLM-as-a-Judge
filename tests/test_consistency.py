import json

import pytest

from src.judge.evaluator import SCORE_KEYS, JudgeClient, JudgeConfig
from src.reliability.consistency import (
    ConsistencyInputError,
    compute_consistency,
    icc_oneway,
    load_runs,
    main,
    run,
    run_repeated_evaluations,
)
from src.reliability.run_dir import RunDirError

QUESTIONS = [
    {
        "question_id": "q1",
        "question": "Capitale de la France ?",
        "reference_answer": "Paris",
    },
    {"question_id": "q2", "question": "2 + 2 ?", "reference_answer": "4"},
]
RESPONSES = [
    {"question_id": q, "model": m, "response": f"{m} {q}", "status": "success"}
    for q in ("q1", "q2")
    for m in ("alpha", "beta")
]


def judge_json(score):
    payload = {k: score for k in SCORE_KEYS}
    payload["justification"] = "ok"
    return json.dumps(payload)


class CyclingJudge(JudgeClient):
    """Faux juge : renvoie les scores d'une liste en boucle, sans réseau."""

    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def complete(self, prompt, **params):
        self.calls.append(params)
        return judge_json(self.scores[(len(self.calls) - 1) % len(self.scores)])


def record(qid, model, score, repeat, status="success", run_id="r1"):
    out = {
        "question_id": qid,
        "model": model,
        "status": status,
        "repeat": repeat,
        "run_id": run_id,
        "judge_params": {"temperature": 0.0},
    }
    out.update({k: score for k in SCORE_KEYS})
    out["overall_score"] = float(score) if status == "success" else None
    return out


# --- exécution répétée -------------------------------------------------------


def test_repeated_runs_are_saved_with_run_id_and_fixed_params(tmp_path):
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps(RESPONSES), encoding="utf-8")
    client = CyclingJudge([4])
    config = JudgeConfig(model="fake", temperature=0.0, max_tokens=256)

    paths = run_repeated_evaluations(
        responses,
        QUESTIONS,
        client,
        k=3,
        config=config,
        output_dir=tmp_path / "runs",
        question_ids=["q1"],
        run_id="test-run",
    )

    assert [p.name for p in paths] == [f"test-run_rep{i}.json" for i in (1, 2, 3)]
    assert len(client.calls) == 6  # 2 réponses (q1) x 3 répétitions
    assert all(c == {"temperature": 0.0, "max_tokens": 256} for c in client.calls)
    records = load_runs(tmp_path / "runs")
    assert len(records) == 6
    assert {r["run_id"] for r in records} == {"test-run"}
    assert sorted({r["repeat"] for r in records}) == [1, 2, 3]
    meta = json.loads(
        (tmp_path / "runs" / "test-run_meta.json").read_text(encoding="utf-8")
    )
    assert meta["k"] == 3 and meta["question_ids"] == ["q1"]
    assert meta["judge_params"]["max_tokens"] == 256


def test_repeated_runs_require_k_at_least_two(tmp_path):
    with pytest.raises(ValueError):
        run_repeated_evaluations(
            tmp_path / "x.json", QUESTIONS, CyclingJudge([3]), k=1, output_dir=tmp_path
        )


def test_unstable_judge_is_detected_end_to_end(tmp_path):
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps(RESPONSES), encoding="utf-8")
    # 4 réponses par répétition : la note de chaque réponse change à chaque passage.
    client = CyclingJudge([5, 5, 5, 5, 2, 2, 2, 2])
    run_repeated_evaluations(
        responses, QUESTIONS, client, k=2, output_dir=tmp_path / "runs", run_id="r"
    )
    report = run(runs=tmp_path / "runs", output_path=tmp_path / "report.json")
    assert report["global"]["unstable_items"] == 4
    assert report["global"]["overall_score"]["exact_match_rate"] == 0.0
    assert (tmp_path / "report.json").exists()


# --- analyse -----------------------------------------------------------------


def test_perfectly_stable_judge():
    records = [
        record(f"q{i}", "a", 1 + i % 5, rep) for i in range(5) for rep in (1, 2, 3)
    ]
    report = compute_consistency(records)

    assert report["global"]["items"] == 5
    assert report["global"]["overall_score"]["exact_match_rate"] == 1.0
    assert report["global"]["overall_score"]["mean_std"] == 0.0
    assert report["icc_overall_score"] == {"value": 1.0, "items": 5, "k": 3}
    assert report["unstable_items"] == []
    assert report["summary"]["fixed_params"] is True


def test_partially_unstable_items_are_listed():
    records = [record("q1", "a", 4, rep) for rep in (1, 2, 3)]
    records += [record("q2", "b", s, rep) for rep, s in ((1, 2), (2, 5), (3, 3))]
    report = compute_consistency(records)

    assert [(u["question_id"], u["model"]) for u in report["unstable_items"]] == [
        ("q2", "b")
    ]
    assert report["per_model"]["a"]["unstable_items"] == 0
    assert report["per_model"]["b"]["accuracy"]["exact_match_rate"] == 0.0
    item = next(i for i in report["items"] if i["question_id"] == "q2")
    assert item["stats"]["overall_score"]["range"] == 3.0
    assert item["stats"]["overall_score"]["std"] == pytest.approx(1.5275, abs=1e-4)


def test_failed_records_are_excluded_and_single_runs_ignored():
    records = [
        record("q1", "a", 4, 1),
        record("q1", "a", 4, 2),
        record("q1", "a", 4, 3, "error"),
    ]
    records.append(record("q2", "a", 3, 1))
    report = compute_consistency(records)
    assert report["summary"]["failed_excluded"] == 1
    assert report["global"]["items"] == 1
    assert report["items"][0]["repeats"] == 2


def test_icc_hand_checked_and_degenerate():
    # Deux éléments, deux répétitions : [[1,2],[4,5]] -> MSB=9, MSW=0.5, ICC=8.5/9.5.
    assert icc_oneway([[1, 2], [4, 5]]) == pytest.approx(0.8947, abs=1e-4)
    assert icc_oneway([[3, 3], [3, 3]]) is None
    assert icc_oneway([[1, 2]]) is None


def test_empty_input():
    report = compute_consistency([])
    assert report["global"] == {"items": 0}
    assert report["icc_overall_score"]["value"] is None


# --- run_id et dossier du run --------------------------------------------------


def test_two_runs_are_not_merged():
    records = [
        record(f"q{i}", "a", 3, rep, run_id="r1") for i in range(3) for rep in (1, 2, 3)
    ]
    records += [
        record(f"q{i}", "a", 5, rep, run_id="r2") for i in range(3) for rep in (1, 2, 3)
    ]
    with pytest.raises(ConsistencyInputError, match="plusieurs run_id"):
        compute_consistency(records)
    report = compute_consistency(records, run_id="r2")
    assert report["icc_overall_score"]["k"] == 3
    assert all(item["repeats"] == 3 for item in report["items"])
    assert report["summary"]["run_ids"] == ["r2"]


def test_duplicate_repeat_is_rejected():
    records = [
        record("q1", "a", 4, 1),
        record("q1", "a", 4, 1),
        record("q1", "a", 4, 2),
    ]
    with pytest.raises(ConsistencyInputError, match="double"):
        compute_consistency(records)


def write_repeats(folder, run_id, score):
    folder.mkdir(parents=True, exist_ok=True)
    for rep in (1, 2):
        data = [
            record(f"q{i}", "a", score + i % 2, rep, run_id=run_id) for i in range(3)
        ]
        (folder / f"{run_id}_rep{rep}.json").write_text(
            json.dumps(data), encoding="utf-8"
        )


def test_run_dir_uses_latest_campaign_and_lists_ignored(tmp_path):
    run_dir = tmp_path / "judge_runs" / "2026-12-17"
    write_repeats(run_dir / "consistency", "20261217T100000Z-aaaaaa", 3)
    write_repeats(run_dir / "consistency", "20261218T100000Z-bbbbbb", 4)
    report = run(run_dir)
    assert report["summary"]["run_ids"] == ["20261218T100000Z-bbbbbb"]
    assert report["summary"]["ignored_run_ids"] == ["20261217T100000Z-aaaaaa"]
    assert report["icc_overall_score"]["k"] == 2
    assert (run_dir / "reports" / "consistency.json").is_file()
    older = run(run_dir, run_id="20261217T100000Z-aaaaaa")
    assert older["summary"]["run_ids"] == ["20261217T100000Z-aaaaaa"]


def test_single_judge_run_without_repeats_is_a_clear_error(tmp_path, capsys):
    run_dir = tmp_path / "judge_runs" / "2026-12-17"
    (run_dir / "evaluations").mkdir(parents=True)
    (run_dir / "evaluations" / "evaluations_judge_subset.json").write_text(
        json.dumps([{"question_id": "q1", "model": "a", "status": "success"}]),
        encoding="utf-8",
    )
    with pytest.raises(RunDirError, match="une seule évaluation par réponse"):
        run(run_dir)
    assert main(["--run-dir", str(run_dir)]) == 1
    assert "run_consistency.py" in capsys.readouterr().err
    assert not (run_dir / "reports").exists()


def test_files_without_repeat_field_are_rejected(tmp_path):
    folder = tmp_path / "consistency"
    folder.mkdir()
    (folder / "x_rep1.json").write_text(
        json.dumps([{"question_id": "q1"}]), encoding="utf-8"
    )
    with pytest.raises(RunDirError, match="repeat"):
        run(runs=folder, output_path=tmp_path / "out.json")
