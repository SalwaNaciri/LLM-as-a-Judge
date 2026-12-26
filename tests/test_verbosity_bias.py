import json

import pytest

from src.judge.evaluator import SCORE_KEYS
from src.reliability.run_dir import RunDirError
from src.reliability.verbosity_bias import (
    answer_length,
    compute_verbosity_bias,
    main,
    pairwise_longer_wins,
    response_lengths,
    run,
)


def response(qid, model, words, tokens=None, status="success"):
    return {
        "question_id": qid,
        "model": model,
        "response": " ".join(["mot"] * words),
        "output_tokens": tokens,
        "status": status,
    }


def evaluation(qid, model, score, status="success"):
    record = {"question_id": qid, "model": model, "status": status}
    record.update({k: score for k in SCORE_KEYS})
    record["overall_score"] = float(score)
    return record


def pair(qid, shown_a, shown_b, winner_position):
    winner_model = {"A": shown_a, "B": shown_b}.get(winner_position)
    return {
        "question_id": qid,
        "model_a": shown_a,
        "model_b": shown_b,
        "winner_position": winner_position,
        "winner_model": winner_model,
        "status": "success",
    }


def biased_dataset():
    """Le juge donne une meilleure note à la réponse la plus longue."""
    responses, evaluations = [], []
    for i in range(6):
        for model, words, score in (("short", 10, 2), ("mid", 50, 3), ("long", 200, 5)):
            responses.append(response(f"q{i}", model, words + i))
            evaluations.append(evaluation(f"q{i}", model, score))
    return responses, evaluations


def test_length_prefers_output_tokens_then_words():
    assert answer_length(response("q", "m", 3, tokens=42)) == (42, "output_tokens")
    assert answer_length(response("q", "m", 3, tokens=None)) == (3, "words")
    assert answer_length({"response": "  "}) == (None, None)
    assert response_lengths([response("q", "m", 3, status="error")]) == {}


def test_biased_judge_global_and_within_question():
    responses, evaluations = biased_dataset()
    report = compute_verbosity_bias(responses, evaluations)

    assert report["summary"]["joined"] == 18
    assert report["summary"]["length_sources"] == {"words": 18}
    assert report["global"]["overall_score"]["rho"] > 0.9
    assert report["within_question"]["overall_score"]["rho"] > 0.9
    assert report["within_question"]["overall_score"]["questions"] == 6
    assert report["effect_size"] == {
        "n_questions": 6,
        "mean_diff": 3.0,
        "cohens_d": None,
    }
    assert report["per_model"]["long"]["mean_overall_score"] == 5.0


def test_unbiased_judge_has_no_within_question_correlation():
    responses, evaluations = [], []
    for i in range(8):
        for model, words in (("a", 10), ("b", 100)):
            responses.append(response(f"q{i}", model, words))
            # Le score dépend de la question, pas de la longueur.
            evaluations.append(evaluation(f"q{i}", model, 1 + i % 5))
    report = compute_verbosity_bias(responses, evaluations)
    assert "constant_score" in report["within_question"]["overall_score"]["flags"]
    assert report["effect_size"]["mean_diff"] == 0.0


def test_degenerate_inputs_are_flagged_not_raised():
    report = compute_verbosity_bias([], [])
    assert report["global"]["overall_score"]["flags"] == ["insufficient_data"]
    assert report["pairwise"]["rate"] is None

    same_length = [response(f"q{i}", "m", 5) for i in range(4)]
    scores = [evaluation(f"q{i}", "m", 1 + i) for i in range(4)]
    flags = compute_verbosity_bias(same_length, scores)["global"]["overall_score"][
        "flags"
    ]
    assert flags == ["constant_length"]


def test_failed_evaluations_are_ignored():
    responses, evaluations = biased_dataset()
    evaluations[0]["status"] = "error"
    assert compute_verbosity_bias(responses, evaluations)["summary"]["joined"] == 17


def test_pairwise_longer_answer_win_rate():
    lengths = response_lengths(
        [
            response("q1", "short", 5),
            response("q1", "long", 50),
            response("q1", "same", 5),
        ]
    )
    records = [
        pair("q1", "short", "long", "B"),  # longue gagne
        pair("q1", "long", "short", "A"),  # longue gagne
        pair("q1", "long", "short", "B"),  # courte gagne
        pair("q1", "long", "short", "tie"),
        pair("q1", "short", "same", "A"),  # même longueur
        pair("q1", "long", "unknown", "A"),  # longueur inconnue
    ]
    result = pairwise_longer_wins(records, lengths)
    assert (result["n"], result["longer_wins"], result["rate"]) == (3, 2, 0.6667)
    assert result["excluded"] == {"ties": 1, "equal_length": 1, "missing_length": 1}
    low, high = result["ci95"]
    assert low < 0.6667 < high


def write_run(root, responses, evaluations, pairwise=None):
    run_dir = root / "judge_runs" / "r1"
    for name, data in (
        ("responses", responses),
        ("evaluations", evaluations),
        ("pairwise", pairwise),
    ):
        if data is None:
            continue
        (run_dir / name).mkdir(parents=True)
        (run_dir / name / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return run_dir


def test_run_reads_run_dir_and_writes_report_inside_it(tmp_path):
    responses, evaluations = biased_dataset()
    run_dir = write_run(tmp_path, responses, evaluations)
    report = run(run_dir)
    saved = json.loads(
        (run_dir / "reports" / "verbosity_bias.json").read_text(encoding="utf-8")
    )
    assert saved["summary"]["joined"] == 18
    assert saved["pairwise"]["n"] == 0
    assert report["warnings"] and "pairwise" in report["warnings"][0]


def test_missing_required_folder_is_a_clear_error(tmp_path, capsys):
    responses, _ = biased_dataset()
    run_dir = write_run(tmp_path, responses, None)
    with pytest.raises(RunDirError, match="evaluations"):
        run(run_dir)
    assert main(["--run-dir", str(run_dir)]) == 1
    assert "evaluations" in capsys.readouterr().err
    assert not (run_dir / "reports").exists()


def test_missing_explicit_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run(
            responses=tmp_path / "absent.json",
            evaluations=tmp_path / "absent.json",
            output_path=tmp_path / "out.json",
        )


def test_explicit_paths_still_supported(tmp_path):
    responses, evaluations = biased_dataset()
    (tmp_path / "responses.json").write_text(json.dumps(responses), encoding="utf-8")
    (tmp_path / "evaluations.json").write_text(
        json.dumps(evaluations), encoding="utf-8"
    )
    out = tmp_path / "out.json"
    run(
        responses=tmp_path / "responses.json",
        evaluations=tmp_path / "evaluations.json",
        output_path=out,
    )
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["joined"] == 18
