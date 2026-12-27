"""Tests de la section « Test en direct » : clients factices, aucun appel réseau."""

import json
from pathlib import Path

import pytest

from dashboard import live
from dashboard.live import combine_orders, redact_secrets, run_live_test
from src.judge.evaluator import JudgeClient

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
RESULTS = Path(__file__).parent / "fixtures" / "dashboard_results"

SCORES = {
    "accuracy": 5,
    "relevance": 5,
    "completeness": 4,
    "clarity": 4,
    "instruction_following": 5,
    "justification": "Réponse correcte.",
}


def fake_generate(answers: dict[str, str], fail: dict[str, Exception] | None = None):
    calls: list[str] = []

    def generate(provider, messages):
        calls.append(provider)
        assert messages and "Question" in messages[0]["content"]
        if fail and provider in fail:
            raise fail[provider]
        return answers[provider], 0.5

    generate.calls = calls
    return generate


class FakeJudge(JudgeClient):
    """Note toutes les réponses ; pour le pairwise, `winner_for` choisit A ou B."""

    model = "fake/judge"

    def __init__(self, winner_for=None):
        self.prompts: list[str] = []
        self.winner_for = winner_for or (lambda prompt: "A")

    def complete(self, prompt, **params):
        self.prompts.append(prompt)
        # Balise fermante : présente seulement dans le bloc de données du pairwise.
        if "</answer_a>" in prompt:
            return json.dumps(
                {"winner": self.winner_for(prompt), "justification": "ok"}
            )
        return json.dumps(SCORES)


def longer_wins(prompt: str) -> str:
    """Gagnant stable : la réponse « longue », quelle que soit sa position."""
    position_a = prompt.find("LONGUE")
    position_b = prompt.find("courte")
    return "A" if position_a < position_b else "B"


def test_answers_scores_and_pairwise_agreement():
    generate = fake_generate({"groq": "réponse LONGUE", "cohere": "réponse courte"})
    judge = FakeJudge(winner_for=longer_wins)
    result = run_live_test(
        "Qu'est-ce que le RAG ?",
        models=["groq", "cohere"],
        reference_answer="Retrieval-augmented generation",
        generate=generate,
        judge_client=judge,
    )
    assert generate.calls == ["groq", "cohere"]
    assert [m.status for m in result.models] == ["success", "success"]
    groq = result.models[0]
    assert groq.latency_s == 0.5
    assert groq.evaluation["status"] == "success"
    assert groq.evaluation["overall_score"] == 4.6
    assert groq.evaluation["justification"] == "Réponse correcte."
    assert len(result.pairs) == 1
    pair = result.pairs[0]
    assert len(pair.runs) == 2
    assert {run["model_a"] for run in pair.runs} == {"groq", "cohere"}
    assert pair.verdict == "groq"


def test_disagreement_between_orders_is_a_tie():
    generate = fake_generate({"groq": "a", "cohere": "b"})
    result = run_live_test(
        "Question ?",
        models=["groq", "cohere"],
        generate=generate,
        judge_client=FakeJudge(winner_for=lambda prompt: "A"),
    )
    assert result.pairs[0].verdict == "tie"
    assert "désaccord" in result.pairs[0].note


def test_one_failing_model_does_not_stop_the_others():
    generate = fake_generate(
        {"groq": "a", "zai": "c"}, fail={"cohere": RuntimeError("quota dépassé")}
    )
    judge = FakeJudge()
    result = run_live_test(
        "Question ?",
        models=["groq", "cohere", "zai"],
        generate=generate,
        judge_client=judge,
    )
    status = {m.model: m.status for m in result.models}
    assert status == {"groq": "success", "cohere": "error", "zai": "success"}
    cohere = result.models[1]
    assert "quota dépassé" in cohere.error and cohere.evaluation is None
    assert result.models[0].evaluation["status"] == "success"
    assert result.models[2].evaluation["status"] == "success"
    assert [p.pair for p in result.pairs] == [("groq", "zai")]


def test_empty_answer_is_an_error_and_not_judged():
    result = run_live_test(
        "Question ?",
        models=["groq", "cohere"],
        generate=fake_generate({"groq": "  ", "cohere": "b"}),
        judge_client=FakeJudge(),
    )
    assert result.models[0].status == "error" and result.models[0].evaluation is None
    assert result.pairs == []


def test_api_keys_are_never_shown(monkeypatch):
    secret = "gsk_live_test_secret_value_123"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    generate = fake_generate(
        {"cohere": "b"},
        fail={"groq": RuntimeError(f"AuthenticationError: bad key {secret}")},
    )
    result = run_live_test(
        "Question ?",
        models=["groq", "cohere"],
        generate=generate,
        judge_client=FakeJudge(),
    )
    assert secret not in result.models[0].error
    assert "***" in result.models[0].error


def test_redact_secrets_masks_known_patterns():
    text = redact_secrets(
        "Bearer abcdefghijklmnop sk-1234567890abcdef api_key=zzzzzzzzzzzz"
    )
    assert "abcdefghijklmnop" not in text
    assert "sk-1234567890abcdef" not in text
    assert "zzzzzzzzzzzz" not in text


def test_judge_not_configured_keeps_the_answers():
    def no_judge():
        raise ValueError("Aucun modèle juge configuré : définis JUDGE_MODEL")

    result = run_live_test(
        "Question ?",
        models=["groq"],
        generate=fake_generate({"groq": "a"}),
        judge_factory=no_judge,
    )
    assert result.models[0].status == "success" and result.models[0].answer == "a"
    assert "JUDGE_MODEL" in result.judge_error


def test_judge_error_becomes_an_error_evaluation():
    class BrokenJudge(JudgeClient):
        def complete(self, prompt, **params):
            raise RuntimeError("judge down")

    result = run_live_test(
        "Question ?",
        models=["groq", "cohere"],
        generate=fake_generate({"groq": "a", "cohere": "b"}),
        judge_client=BrokenJudge(),
    )
    assert result.models[0].evaluation["status"] == "error"
    assert result.pairs[0].verdict is None


def test_pairwise_can_be_disabled():
    judge = FakeJudge()
    result = run_live_test(
        "Question ?",
        models=["groq", "cohere"],
        pairwise=False,
        generate=fake_generate({"groq": "a", "cohere": "b"}),
        judge_client=judge,
    )
    assert result.pairs == [] and len(judge.prompts) == 2


def test_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    run_live_test(
        "Question ?",
        models=["groq", "cohere"],
        generate=fake_generate({"groq": "a", "cohere": "b"}),
        judge_client=FakeJudge(),
    )
    assert list(tmp_path.iterdir()) == []


def test_invalid_input():
    with pytest.raises(ValueError):
        run_live_test("   ", models=["groq"], generate=fake_generate({}))
    with pytest.raises(ValueError):
        run_live_test("Question ?", models=[], generate=fake_generate({}))


def test_combine_orders():
    ok = {"status": "success"}
    assert (
        combine_orders([{**ok, "winner": "groq"}, {**ok, "winner": "groq"}])[0]
        == "groq"
    )
    assert (
        combine_orders([{**ok, "winner": "tie"}, {**ok, "winner": "tie"}])[0] == "tie"
    )
    assert (
        combine_orders([{**ok, "winner": "groq"}, {**ok, "winner": "cohere"}])[0]
        == "tie"
    )
    assert combine_orders([{**ok, "winner": "groq"}, {"status": "error"}])[0] is None


def judged(answers, **kwargs):
    kwargs.setdefault("judge_client", FakeJudge(winner_for=longer_wins))
    return run_live_test(
        "Question ?",
        models=list(answers),
        generate=fake_generate(answers),
        **kwargs,
    )


def test_winner_of_the_pairwise_comparisons():
    result = judged({"groq": "réponse LONGUE", "cohere": "réponse courte"})
    winner = live.pick_winner(result)
    assert winner.model == "groq" and not winner.incomplete
    assert "1 point" in winner.rule


def test_equal_points_and_scores_is_a_tie():
    # Juge qui répond toujours « A » : désaccord entre les deux ordres.
    result = judged({"groq": "a", "cohere": "b"}, judge_client=FakeJudge())
    winner = live.pick_winner(result)
    assert winner.model is None
    assert winner.message == "Égalité entre groq et cohere"


def test_overall_score_breaks_a_tie():
    result = judged({"groq": "a", "cohere": "b"}, judge_client=FakeJudge())
    result.models[1].evaluation["overall_score"] = 5.0
    assert live.pick_winner(result).model == "cohere"


def test_no_winner_with_a_single_answer():
    winner = live.pick_winner(judged({"groq": "a"}))
    assert winner.model is None and "deux réponses" in winner.message


def test_winner_without_pairwise_uses_the_overall_score():
    result = judged({"groq": "a", "cohere": "b"}, pairwise=False)
    result.models[0].evaluation["overall_score"] = 3.0
    assert live.pick_winner(result).model == "cohere"


def test_no_winner_when_a_comparison_failed():
    result = judged({"groq": "a", "cohere": "b"})
    result.pairs[0].verdict = None
    winner = live.pick_winner(result)
    assert winner.model is None and winner.incomplete


def test_empty_answer_is_retried_with_a_larger_budget(monkeypatch):
    from types import SimpleNamespace

    from src.models import candidate_runner

    budgets = []

    def fake(provider, messages, max_tokens=None):
        budgets.append(max_tokens)
        content = "" if max_tokens is None else "réponse"
        return SimpleNamespace(content=content, latency_seconds=1.0)

    monkeypatch.setattr(candidate_runner, "generate_candidate", fake)
    assert live.default_generate("zai", []) == ("réponse", 2.0)
    assert budgets == [None, 8192]
    budgets.clear()
    assert live.default_generate("groq", []) == ("", 1.0)
    assert budgets == [None]


def live_app(monkeypatch) -> AppTest:
    monkeypatch.setenv("DASHBOARD_RUN_DIR", str(RESULTS))
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    app.sidebar.radio[0].set_value("Test en direct").run()
    assert not app.exception
    return app


def test_section_shows_the_form_without_calling_anything(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("aucun appel sans soumission du formulaire")

    monkeypatch.setattr(live, "default_generate", forbidden)
    monkeypatch.setattr(live, "default_judge_client", forbidden)
    app = live_app(monkeypatch)
    assert app.header[0].value == "Test en direct"
    assert app.multiselect(key="live_models").value == ["groq", "cohere"]
    assert app.checkbox(key="live_pairwise").value is True


def test_submitting_the_form_shows_answers_scores_and_verdicts(monkeypatch):
    monkeypatch.setattr(
        live,
        "default_generate",
        fake_generate({"groq": "réponse LONGUE", "cohere": "réponse courte"}),
    )
    monkeypatch.setattr(
        live, "default_judge_client", lambda: FakeJudge(winner_for=longer_wins)
    )
    app = live_app(monkeypatch)
    app.text_area(key="live_question").input("Qu'est-ce que le RAG ?")
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    rendered = " ".join(md.value for md in app.markdown)
    assert "réponse LONGUE" in rendered and "Réponse correcte." in rendered
    assert any(e.label.startswith("groq · 0.50 s") for e in app.expander)
    assert len(app.dataframe) == 2  # scores + paires
    pairs = app.dataframe[1].value
    assert pairs["verdict"].tolist() == ["groq"]
    assert any("Vainqueur : groq" in s.value for s in app.success)
    assert any("référence" in w.value for w in app.warning)


def test_submitting_without_question_warns(monkeypatch):
    app = live_app(monkeypatch)
    app.button[0].click().run()
    assert app.warning and "question" in app.warning[0].value
