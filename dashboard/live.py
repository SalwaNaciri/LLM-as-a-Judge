"""Section « Test en direct » : une nouvelle question, les réponses des modèles
et le verdict du juge, sans rien écrire sur le disque.

La logique (`run_live_test`) est séparée de l'affichage : le générateur des
modèles candidats et le client du juge sont injectables, ce qui permet de la
tester avec des clients factices, sans appel réseau. Par défaut, elle réutilise
le runner des candidats (`generate_candidate`), `evaluate_answer` et
`compare_pair`.

Garanties :
- un modèle qui échoue n'empêche pas les autres d'être générés et jugés ;
- les messages d'erreur sont nettoyés des clés API avant affichage ;
- rien n'est écrit dans results/ (ni ailleurs).
"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations
from time import perf_counter
from typing import Any

import pandas as pd
import streamlit as st

from src.judge.evaluator import SCORE_KEYS, JudgeClient, JudgeConfig, evaluate_answer
from src.judge.pairwise import compare_pair
from src.models.candidate_models import CANDIDATE_MODELS

LIVE_QUESTION_ID = "live"
DEFAULT_MODELS = ("groq", "cohere")
LANGUAGES = ("fr", "en")
SESSION_KEY = "live_test_result"

# Une génération : (provider, messages) -> (texte, latence en secondes).
Generate = Callable[[str, list[dict[str, str]]], tuple[str, float]]

# Valeurs qui ressemblent à des secrets, masquées même si elles ne viennent
# pas de l'environnement (clé recopiée dans un message d'erreur d'un fournisseur).
_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|gsk|pk|rk)[-_][A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(
        r"(?i)((?:api[_-]?key|token|secret)\s*[=:]\s*)[\"']?[A-Za-z0-9._\-]{8,}"
    ),
)
_SECRET_ENV_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
MASK = "***"


def redact_secrets(text: str) -> str:
    """Masque les clés API (valeurs de l'environnement et motifs connus)."""
    cleaned = str(text)
    for name, value in os.environ.items():
        if (
            value
            and len(value) >= 8
            and any(h in name.upper() for h in _SECRET_ENV_HINTS)
        ):
            cleaned = cleaned.replace(value, MASK)
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub(
            lambda m: (m.group(1) if m.groups() else "") + MASK, cleaned
        )
    return cleaned


def _error_text(exc: BaseException) -> str:
    return redact_secrets(f"{type(exc).__name__}: {exc}")


@dataclass
class ModelResult:
    model: str
    status: str = "error"
    answer: str = ""
    latency_s: float | None = None
    error: str | None = None
    evaluation: dict[str, Any] | None = None


@dataclass
class PairResult:
    pair: tuple[str, str]
    runs: list[dict[str, Any]] = field(default_factory=list)
    verdict: str | None = None  # nom du modèle gagnant, "tie", ou None si incomplet
    note: str = ""


@dataclass
class LiveResult:
    question: str
    language: str
    models: list[ModelResult]
    pairs: list[PairResult]
    judge_error: str | None = None
    has_reference: bool = True


@dataclass
class Winner:
    model: str | None  # None : égalité ou pas de vainqueur
    message: str
    rule: str = ""
    incomplete: bool = False  # un appel au juge a échoué


def pick_winner(live: LiveResult) -> Winner:
    """Désigne le modèle gagnant à partir des verdicts du juge.

    Avec les paires : victoire = 1 point, égalité = 0,5 ; à égalité de points,
    la note globale départage. Sans les paires : la note globale seule. Aucun
    vainqueur avec moins de deux réponses jugées ou une paire incomplète.
    """
    scores = {
        item.model: item.evaluation.get("overall_score")
        for item in live.models
        if item.evaluation and item.evaluation.get("status") == "success"
    }
    incomplete = any(
        item.evaluation and item.evaluation.get("status") != "success"
        for item in live.models
    ) or any(pair.verdict is None for pair in live.pairs)

    if live.pairs:
        if any(pair.verdict is None for pair in live.pairs):
            return Winner(
                None,
                "Pas de vainqueur : une comparaison par paires a échoué.",
                incomplete=True,
            )
        points: dict[str, float] = {}
        for pair in live.pairs:
            for model in pair.pair:
                if pair.verdict == model:
                    gained = 1.0
                elif pair.verdict == "tie":
                    gained = 0.5
                else:
                    gained = 0.0
                points[model] = points.get(model, 0.0) + gained
        rule = (
            "Règle : victoire = 1 point, égalité = 0,5 dans les comparaisons "
            "par paires ; à égalité de points, la note globale départage."
        )
    else:
        if len(scores) < 2:
            return Winner(
                None,
                "Pas de vainqueur : il faut au moins deux réponses jugées.",
                incomplete=incomplete,
            )
        points = dict(scores)
        rule = "Règle : meilleure note globale (comparaison par paires désactivée)."

    best = max(points.values())
    leaders = [model for model, value in points.items() if value == best]
    if len(leaders) > 1 and all(model in scores for model in leaders):
        top = max(scores[model] for model in leaders)
        leaders = [model for model in leaders if scores[model] == top]
    if len(leaders) == 1:
        return Winner(leaders[0], f"Vainqueur : {leaders[0]}", rule, incomplete)
    return Winner(None, f"Égalité entre {' et '.join(leaders)}", rule, incomplete)


def build_messages(question: str) -> list[dict[str, str]]:
    """Même prompt que le runner du benchmark pour une question ouverte."""
    from src.benchmark.runner import build_prompt_messages

    return build_prompt_messages({"question_type": "open_ended", "question": question})


def default_generate(
    provider: str, messages: list[dict[str, str]]
) -> tuple[str, float]:
    """Génère avec le runner des candidats (vrais appels API).

    Une réponse vide est retentée une fois avec `empty_retry_max_tokens`
    quand le modèle en définit un (cas de Z.AI).
    """
    from src.models.candidate_runner import generate_candidate

    response = generate_candidate(provider, messages)
    content, latency = response.content, response.latency_seconds
    retry_max_tokens = CANDIDATE_MODELS[provider].empty_retry_max_tokens
    if not (content or "").strip() and retry_max_tokens:
        retry = generate_candidate(provider, messages, max_tokens=retry_max_tokens)
        content, latency = retry.content, latency + retry.latency_seconds
    return content, latency


def default_judge_client() -> JudgeClient:
    """Client du juge réel (JUDGE_MODEL) ; lève ValueError s'il n'est pas configuré."""
    from src.judge.client import LiteLLMJudgeClient

    return LiteLLMJudgeClient()


def combine_orders(runs: list[dict[str, Any]]) -> tuple[str | None, str]:
    """Verdict final d'une paire jugée dans les deux ordres.

    Même gagnant dans les deux ordres -> ce modèle ; égalité dans les deux ->
    égalité ; verdicts différents -> égalité (désaccord, possible biais de
    position) ; un ordre en erreur -> pas de verdict.
    """
    if len(runs) != 2 or any(run.get("status") != "success" for run in runs):
        return None, "incomplet : un des deux ordres a échoué"
    winners = [run.get("winner") or "tie" for run in runs]
    if winners[0] == winners[1]:
        return winners[0], "même verdict dans les deux ordres"
    return "tie", "désaccord entre les deux ordres : égalité"


def run_live_test(
    question: str,
    *,
    models: list[str],
    reference_answer: str = "",
    language: str = "fr",
    pairwise: bool = True,
    generate: Generate | None = None,
    judge_client: JudgeClient | None = None,
    judge_factory: Callable[[], JudgeClient] | None = None,
    judge_config: JudgeConfig | None = None,
) -> LiveResult:
    """Génère, juge et compare les réponses ; n'écrit aucun fichier."""
    question = question.strip()
    if not question:
        raise ValueError("La question est vide.")
    if not models:
        raise ValueError("Choisissez au moins un modèle.")

    generate = generate or default_generate
    messages = build_messages(question)
    reference = reference_answer.strip()

    results: list[ModelResult] = []
    for model in models:
        item = ModelResult(model=model)
        start = perf_counter()
        try:
            answer, latency = generate(model, messages)
        except Exception as exc:  # noqa: BLE001 - un modèle ne bloque pas les autres
            item.latency_s = perf_counter() - start
            item.error = _error_text(exc)
        else:
            item.answer = answer or ""
            item.latency_s = latency
            if item.answer.strip():
                item.status = "success"
            else:
                item.error = "réponse vide"
        results.append(item)

    live = LiveResult(
        question=question,
        language=language,
        models=results,
        pairs=[],
        has_reference=bool(reference),
    )
    answered = [item for item in results if item.status == "success"]
    if not answered:
        return live

    client = judge_client
    if client is None:
        try:
            client = (judge_factory or default_judge_client)()
        except Exception as exc:  # noqa: BLE001 - affiché, les réponses restent visibles
            live.judge_error = _error_text(exc)
            return live

    config = judge_config or JudgeConfig(
        model=str(getattr(client, "model", "unknown")),
        temperature=0.0,
        max_tokens=1024,
    )
    common = {
        "question_id": LIVE_QUESTION_ID,
        "config": config,
        "language": language,
        "question_type": "open_ended",
    }

    for item in answered:
        evaluation = evaluate_answer(
            question, reference, item.answer, client, model=item.model, **common
        )
        if evaluation.get("error"):
            evaluation["error"] = redact_secrets(evaluation["error"])
        item.evaluation = evaluation

    if pairwise:
        for first, second in combinations(answered, 2):
            runs = [
                compare_pair(
                    question,
                    reference,
                    a.model,
                    a.answer,
                    b.model,
                    b.answer,
                    client,
                    **common,
                )
                for a, b in ((first, second), (second, first))
            ]
            for run in runs:
                if run.get("error"):
                    run["error"] = redact_secrets(run["error"])
            verdict, note = combine_orders(runs)
            live.pairs.append(
                PairResult(
                    pair=(first.model, second.model),
                    runs=runs,
                    verdict=verdict,
                    note=note,
                )
            )

    return live


# --------------------------------------------------------------------------
# Affichage
# --------------------------------------------------------------------------


def _scores_frame(models: list[ModelResult]) -> pd.DataFrame:
    rows = []
    for item in models:
        evaluation = item.evaluation or {}
        if evaluation.get("status") != "success":
            continue
        rows.append(
            {
                "model": item.model,
                **{key: evaluation.get(key) for key in SCORE_KEYS},
                "overall_score": evaluation.get("overall_score"),
            }
        )
    return pd.DataFrame(rows)


def _verdict_label(verdict: str | None) -> str:
    if verdict is None:
        return "—"
    return "égalité" if verdict == "tie" else verdict


def render_result(live: LiveResult) -> None:
    if live.judge_error:
        st.error(f"Juge indisponible : {live.judge_error}")

    if not live.has_reference:
        st.warning(
            "Pas de réponse de référence : le juge note sans point de comparaison, "
            "les scores sont moins fiables."
        )

    if not live.judge_error and any(m.status == "success" for m in live.models):
        winner = pick_winner(live)
        if winner.model:
            st.success(f"🏆 {winner.message}")
        else:
            st.info(winner.message)
        if winner.rule:
            st.caption(winner.rule)
        if winner.incomplete:
            st.warning("Résultat incomplet : un appel au juge a échoué.")

    scores = _scores_frame(live.models)
    if not scores.empty:
        st.subheader("Scores du juge (sur 5)")
        st.dataframe(scores, width="stretch", hide_index=True)

    st.subheader("Réponses")
    for item in live.models:
        latency = "—" if item.latency_s is None else f"{item.latency_s:.2f} s"
        with st.expander(f"{item.model} · {latency}", expanded=True):
            if item.status != "success":
                st.error(f"Échec du modèle : {item.error}")
                continue
            st.markdown(item.answer)
            evaluation = item.evaluation
            if evaluation is None:
                continue
            if evaluation.get("status") == "success":
                st.markdown(
                    f"**Justification du juge :** {evaluation.get('justification')}"
                )
            else:
                st.warning(f"Évaluation impossible : {evaluation.get('error')}")

    if live.pairs:
        st.subheader("Comparaisons par paires (deux ordres)")
        rows = []
        for pair in live.pairs:
            orders = [
                f"{run['model_a']} en A : {_verdict_label(run.get('winner')) if run.get('status') == 'success' else 'erreur'}"
                for run in pair.runs
            ]
            rows.append(
                {
                    "paire": f"{pair.pair[0]} vs {pair.pair[1]}",
                    "ordre 1": orders[0],
                    "ordre 2": orders[1],
                    "verdict": _verdict_label(pair.verdict),
                    "note": pair.note,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        for pair in live.pairs:
            for run in pair.runs:
                if run.get("status") == "success":
                    st.caption(
                        f"{run['model_a']} (A) vs {run['model_b']} (B) : {run.get('justification')}"
                    )
                elif run.get("error"):
                    st.caption(
                        f"{run['model_a']} (A) vs {run['model_b']} (B) : erreur — {run['error']}"
                    )


def live_test(bundle: Any, filters: Any) -> None:
    """Section Streamlit ; n'utilise ni le run chargé ni les filtres."""
    st.header("Test en direct")
    st.caption(
        "Pose une nouvelle question : les modèles choisis répondent, puis le juge "
        "note chaque réponse et compare les paires dans les deux ordres. Ces appels "
        "sont réels (clés API du fichier .env) et rien n'est enregistré dans results/."
    )

    with st.form("live_test_form"):
        question = st.text_area("Question", key="live_question")
        reference = st.text_area(
            "Réponse de référence (optionnelle)", key="live_reference"
        )
        language = st.radio("Langue", LANGUAGES, horizontal=True, key="live_language")
        models = st.multiselect(
            "Modèles",
            list(CANDIDATE_MODELS),
            default=list(DEFAULT_MODELS),
            key="live_models",
        )
        pairwise = st.checkbox(
            "Comparaison par paires", value=True, key="live_pairwise"
        )
        submitted = st.form_submit_button("Lancer")

    if submitted:
        if not question.strip():
            st.warning("Écris une question.")
        elif not models:
            st.warning("Choisis au moins un modèle.")
        else:
            with st.spinner("Génération des réponses et évaluation par le juge…"):
                st.session_state[SESSION_KEY] = run_live_test(
                    question,
                    models=models,
                    reference_answer=reference,
                    language=language,
                    pairwise=pairwise,
                )

    live = st.session_state.get(SESSION_KEY)
    if live is not None:
        render_result(live)
