"""Sections du dashboard : vue d'ensemble, comparaison, détails, fiabilité, classement,
test en direct (dashboard/live.py).

Chaque section lit uniquement le `ResultsBundle` chargé une fois par l'app,
applique les filtres partagés et affiche un message d'aide quand une source
manque, au lieu d'échouer.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.data import ResultsBundle, apply_filters
from dashboard.live import live_test

CRITERIA = ["accuracy", "relevance", "completeness", "clarity", "instruction_following"]
SCORES = [*CRITERIA, "overall_score"]


@dataclass
class Filters:
    """Filtres partagés choisis dans la barre latérale (vide = pas de filtre)."""

    categories: list[str] = field(default_factory=list)
    question_types: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)

    def as_kwargs(self) -> dict[str, list[str]]:
        return {
            "categories": self.categories,
            "question_types": self.question_types,
            "models": self.models,
        }

    def active(self) -> bool:
        return bool(self.categories or self.question_types or self.models)


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------


def empty_state(what: str, how: str) -> None:
    """Message affiché quand une source de données est absente."""
    st.info(f"Aucune donnée pour : {what}.\n\n{how}")


def _pct(value: Any) -> str:
    return "—" if value is None or pd.isna(value) else f"{100 * float(value):.1f} %"


def _num(value: Any, digits: int = 3) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.{digits}f}"


def _ci(ci: Any) -> str:
    if not ci:
        return "—"
    return f"[{_pct(ci[0])} ; {_pct(ci[1])}]"


def _successful(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "status" not in frame:
        return frame
    return frame[frame["status"] == "success"]


def _chart(fig) -> None:
    st.plotly_chart(fig, width="stretch")


def _table(frame: pd.DataFrame) -> None:
    st.dataframe(frame, width="stretch", hide_index=True)


def ranking_from_pairwise(pairwise: pd.DataFrame) -> pd.DataFrame:
    """Classement victoires/défaites/égalités calculé à partir des résultats pairwise.

    Utilisé quand aucun classement persistant n'existe. Les deux ordres d'une
    même paire sont fusionnés pour ne pas compter deux fois : même gagnant ->
    une victoire, verdicts contradictoires -> une égalité (incohérence).
    """
    columns = [
        "rank",
        "model",
        "wins",
        "losses",
        "ties",
        "inconsistent",
        "comparisons",
        "points",
    ]
    ok = _successful(pairwise)
    if ok.empty or "pair" not in ok:
        return pd.DataFrame(columns=columns)

    groups: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for _, row in ok.iterrows():
        pair = row.get("pair")
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        key = (str(row.get("question_id")), tuple(sorted(map(str, pair))))
        winner = row.get("winner_model")
        groups.setdefault(key, []).append(
            "tie" if winner is None or pd.isna(winner) else str(winner)
        )

    stats: dict[str, dict[str, int]] = {}
    for (_, pair), verdicts in groups.items():
        for model in pair:
            stats.setdefault(
                model, {"wins": 0, "losses": 0, "ties": 0, "inconsistent": 0}
            )
        inconsistent = len(set(verdicts)) > 1
        outcome = "tie" if inconsistent else verdicts[0]
        for model in pair:
            if inconsistent:
                stats[model]["inconsistent"] += 1
            if outcome == "tie":
                stats[model]["ties"] += 1
            elif outcome == model:
                stats[model]["wins"] += 1
            else:
                stats[model]["losses"] += 1

    frame = pd.DataFrame([{"model": m, **s} for m, s in stats.items()])
    frame["comparisons"] = frame["wins"] + frame["losses"] + frame["ties"]
    frame["points"] = frame["wins"] + 0.5 * frame["ties"]
    frame = frame.sort_values(
        ["wins", "losses", "ties", "model"], ascending=[False, True, False, True]
    )
    frame["rank"] = range(1, len(frame) + 1)
    return frame[columns].reset_index(drop=True)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------


def overview(bundle: ResultsBundle, filters: Filters) -> None:
    st.header("Vue d'ensemble")

    questions = bundle.questions
    st.subheader("Jeu de données")
    if questions.empty:
        empty_state("benchmark", "Fichier attendu : `data/benchmark/benchmark.json`.")
    else:
        cols = st.columns(4)
        cols[0].metric("Questions", len(questions))
        cols[1].metric("Catégories", questions["category"].nunique())
        types = questions["question_type"].value_counts()
        cols[2].metric(
            "QCM / ouvertes",
            f"{types.get('multiple_choice', 0)} / {types.get('open_ended', 0)}",
        )
        missing_difficulty = (
            int(questions["difficulty"].isna().sum())
            if "difficulty" in questions
            else 0
        )
        cols[3].metric("Difficulté non renseignée", missing_difficulty)
        by_category = (
            questions.groupby(["category", "question_type"])
            .size()
            .reset_index(name="questions")
        )
        _chart(
            px.bar(
                by_category,
                x="category",
                y="questions",
                color="question_type",
                title="Questions par catégorie",
            )
        )
        if "language" in questions:
            st.caption(
                "Langues : "
                + ", ".join(
                    f"{k} = {v}"
                    for k, v in questions["language"].value_counts().items()
                )
            )

    st.subheader("Exécutions")
    responses = apply_filters(bundle.responses, **filters.as_kwargs())
    evaluations = apply_filters(bundle.evaluations, **filters.as_kwargs())
    pairwise = apply_filters(bundle.pairwise, **filters.as_kwargs())
    if bundle.is_empty():
        empty_state(
            "réponses, évaluations et comparaisons",
            f"Le run `{bundle.root}` ne contient aucune donnée exploitable dans "
            "`responses/`, `evaluations/` ni `pairwise/`.",
        )
        return

    cols = st.columns(4)
    cols[0].metric("Réponses", len(responses))
    cols[1].metric("Évaluations", len(evaluations))
    cols[2].metric("Comparaisons pairwise", len(pairwise))
    models = sorted(
        set(responses.get("model", pd.Series(dtype=str)).dropna().astype(str))
        | set(evaluations.get("model", pd.Series(dtype=str)).dropna().astype(str))
    )
    cols[3].metric("Modèles", len(models))

    status_frames = []
    for name, frame in (
        ("réponses", responses),
        ("évaluations", evaluations),
        ("pairwise", pairwise),
    ):
        if not frame.empty and "status" in frame:
            counts = frame["status"].fillna("inconnu").value_counts().reset_index()
            counts.columns = ["status", "n"]
            counts.insert(0, "source", name)
            status_frames.append(counts)
    if status_frames:
        st.markdown("**Statuts**")
        _table(pd.concat(status_frames, ignore_index=True))

    with st.expander("Fichiers lus"):
        st.json(bundle.files)


def model_comparison(bundle: ResultsBundle, filters: Filters) -> None:
    st.header("Comparaison des modèles")
    evaluations = _successful(apply_filters(bundle.evaluations, **filters.as_kwargs()))
    responses = _successful(apply_filters(bundle.responses, **filters.as_kwargs()))
    if evaluations.empty and responses.empty:
        empty_state(
            "évaluations et réponses réussies",
            f"Aucune réponse ni évaluation réussie dans `{bundle.root}/responses/` et "
            f"`{bundle.root}/evaluations/` pour ces filtres.",
        )
        return

    quality = pd.DataFrame()
    if not evaluations.empty and set(SCORES) <= set(evaluations.columns):
        st.subheader("Qualité (scores du juge, sur 5)")
        quality = evaluations.groupby("model")[SCORES].mean().round(3)
        quality["n"] = evaluations.groupby("model").size()
        _table(quality.reset_index())
        long = (
            quality[CRITERIA]
            .reset_index()
            .melt(id_vars="model", var_name="critère", value_name="score moyen")
        )
        _chart(
            px.bar(
                long,
                x="critère",
                y="score moyen",
                color="model",
                barmode="group",
                range_y=[0, 5],
                title="Score moyen par critère",
            )
        )

    cost = pd.DataFrame()
    if not responses.empty:
        st.subheader("Latence et coût")
        agg: dict[str, Any] = {}
        if "latency_s" in responses:
            agg.update(
                latence_mediane_s=("latency_s", "median"),
                latence_p90_s=("latency_s", lambda s: s.quantile(0.9)),
            )
            _chart(
                px.box(
                    responses,
                    x="model",
                    y="latency_s",
                    points="all",
                    title="Distribution de la latence (s)",
                )
            )
        if "cost_usd" in responses:
            agg.update(
                cout_moyen_usd=("cost_usd", "mean"), cout_total_usd=("cost_usd", "sum")
            )
        if "output_tokens" in responses:
            agg.update(tokens_sortie_moyens=("output_tokens", "mean"))
        if agg:
            cost = responses.groupby("model").agg(**agg)
            _table(cost.round(6).reset_index())
        if "cost_usd" in responses:
            _chart(
                px.box(
                    responses,
                    x="model",
                    y="cost_usd",
                    points="all",
                    title="Coût par réponse (USD)",
                )
            )

    if not quality.empty and not cost.empty and "latence_mediane_s" in cost:
        st.subheader("Compromis qualité / latence / coût")
        trade = quality[["overall_score"]].join(cost, how="inner").reset_index()
        size = "cout_moyen_usd" if "cout_moyen_usd" in trade else None
        if size:
            trade["taille"] = trade[size].fillna(0) + 1e-9
        _chart(
            px.scatter(
                trade,
                x="latence_mediane_s",
                y="overall_score",
                size="taille" if size else None,
                color="model",
                text="model",
                hover_data=[c for c in trade.columns if c != "taille"],
                title="Qualité moyenne vs latence médiane (taille = coût moyen)",
            )
        )
        st.caption(
            "En haut à gauche : meilleur compromis (bonne qualité, faible latence)."
        )


def details(bundle: ResultsBundle, filters: Filters) -> None:
    st.header("Détails par question")
    evaluations = apply_filters(bundle.evaluations, **filters.as_kwargs())
    responses = apply_filters(bundle.responses, **filters.as_kwargs())
    if evaluations.empty and responses.empty:
        empty_state("évaluations", "Aucune réponse ni évaluation pour ces filtres.")
        return

    ids = sorted(
        set(evaluations.get("question_id", pd.Series(dtype=str)).astype(str))
        | set(responses.get("question_id", pd.Series(dtype=str)).astype(str))
    )
    question_id = st.selectbox("Question", ids, key="detail_question")
    if question_id is None:
        return

    questions = bundle.questions
    if not questions.empty and "question_id" in questions:
        match = questions[questions["question_id"] == question_id]
        if not match.empty:
            q = match.iloc[0]
            st.markdown(f"**{q.get('question', '')}**")
            st.caption(
                f"{q.get('category', '')} · {q.get('question_type', '')} · "
                f"{q.get('language', '')}"
            )
            choices = q.get("choices")
            if isinstance(choices, list) and choices:
                st.markdown(
                    "\n".join(f"- {chr(65 + i)}. {c}" for i, c in enumerate(choices))
                )
            with st.expander("Réponse de référence"):
                st.write(q.get("reference_answer", ""))

    answers = (
        responses[responses["question_id"].astype(str) == question_id]
        if not responses.empty
        else pd.DataFrame()
    )
    scores = (
        evaluations[evaluations["question_id"].astype(str) == question_id]
        if not evaluations.empty
        else pd.DataFrame()
    )
    models = sorted(
        set(answers.get("model", pd.Series(dtype=str)).astype(str))
        | set(scores.get("model", pd.Series(dtype=str)).astype(str))
    )
    for model in models:
        with st.container(border=True):
            st.markdown(f"#### {model}")
            answer = (
                answers[answers["model"].astype(str) == model]
                if not answers.empty
                else answers
            )
            if not answer.empty:
                row = answer.iloc[0]
                st.write(
                    row.get("response")
                    or f"_(aucune réponse — status {row.get('status')})_"
                )
                st.caption(
                    f"latence {_num(row.get('latency_s'), 2)} s · coût "
                    f"{_num(row.get('cost_usd'), 6)} USD · tokens "
                    f"{_num(row.get('output_tokens'), 0)}"
                )
            evaluation = (
                scores[scores["model"].astype(str) == model]
                if not scores.empty
                else scores
            )
            if not evaluation.empty:
                row = evaluation.iloc[0]
                if row.get("status") == "success":
                    cols = st.columns(len(SCORES))
                    for col, key in zip(cols, SCORES, strict=True):
                        col.metric(key, _num(row.get(key), 2))
                    st.markdown(
                        f"**Justification du juge :** {row.get('justification')}"
                    )
                else:
                    st.warning(f"Évaluation {row.get('status')} : {row.get('error')}")


def _agreement_tab(report: dict[str, Any] | None, run_dir: str) -> None:
    if not report:
        empty_state(
            "accord humain/juge",
            "Générez-le avec `python -m src.reliability.human_agreement "
            f"--run-dir {run_dir}` (notes humaines requises, voir docs/reliability). "
            f"Rapport attendu : `{run_dir}/reports/human_agreement.json`.",
        )
        return
    summary = report.get("summary", {})
    st.caption(
        f"{summary.get('paired_items', 0)} réponses appariées · correcteurs : "
        f"{', '.join(summary.get('scorers', [])) or '—'}"
    )
    rows = [
        {
            "cible": target,
            **{k: v for k, v in m.items() if k != "flags"},
            "drapeaux": ", ".join(m.get("flags", [])),
        }
        for target, m in report.get("global", {}).items()
    ]
    frame = pd.DataFrame(rows)
    _table(frame)
    if not frame.empty and frame["kappa_quadratic"].notna().any():
        _chart(
            px.bar(
                frame,
                x="cible",
                y=["spearman", "kappa_quadratic"],
                barmode="group",
                range_y=[-1, 1],
                title="Accord humain/juge par critère",
            )
        )
    per_model = [
        {
            "model": model,
            "cible": target,
            "n": m["n"],
            "spearman": m["spearman"],
            "kappa_quadratic": m["kappa_quadratic"],
            "mae": m["mae"],
        }
        for model, targets in report.get("per_model", {}).items()
        for target, m in targets.items()
    ]
    if per_model:
        with st.expander("Par modèle"):
            _table(pd.DataFrame(per_model))


def _position_tab(report: dict[str, Any] | None, run_dir: str) -> None:
    if not report:
        empty_state(
            "biais de position",
            "Générez-le avec `python -m src.reliability.position_bias "
            f"--run-dir {run_dir}` (résultats pairwise requis). "
            f"Rapport attendu : `{run_dir}/reports/position_bias.json`.",
        )
        return
    glob = report.get("global", {})
    flip, win_a = glob.get("flip", {}), glob.get("position_a_win", {})
    cols = st.columns(3)
    cols[0].metric("Taux d'inversion", _pct(flip.get("rate")), help="0 % sans biais")
    cols[1].metric(
        "Victoires de la position A", _pct(win_a.get("rate")), help="50 % sans biais"
    )
    cols[2].metric("p (test binomial vs 50 %)", _num(win_a.get("binom_p_vs_50"), 4))
    st.caption(
        f"Inversion : n = {flip.get('n')} paires, IC95 {_ci(flip.get('ci95'))} · "
        f"Position A : n = {win_a.get('n')} verdicts, IC95 {_ci(win_a.get('ci95'))} · "
        f"égalités : {win_a.get('ties')} · exclues (échecs) : "
        f"{report.get('summary', {}).get('failed_excluded')}"
    )
    by_model = report.get("by_model", {})
    if by_model:
        frame = pd.DataFrame(
            [
                {
                    "model": m,
                    "victoire en A": v["win_when_a"]["rate"],
                    "victoire en B": v["win_when_b"]["rate"],
                    "écart A - B": v["delta_a_minus_b"],
                }
                for m, v in by_model.items()
            ]
        )
        _chart(
            px.bar(
                frame,
                x="model",
                y=["victoire en A", "victoire en B"],
                barmode="group",
                range_y=[0, 1],
                title="Taux de victoire selon la position affichée",
            )
        )
    for title, key in (
        ("Par paire de modèles", "by_model_pair"),
        ("Par type de question", "by_question_type"),
    ):
        groups = report.get(key, {})
        if groups:
            with st.expander(title):
                _table(
                    pd.DataFrame(
                        [
                            {
                                "groupe": g,
                                "comparaisons": v["comparisons"],
                                "inversion": v["flip"]["rate"],
                                "n paires": v["flip"]["n"],
                                "victoire A": v["position_a_win"]["rate"],
                                "n verdicts": v["position_a_win"]["n"],
                            }
                            for g, v in groups.items()
                        ]
                    )
                )


def _verbosity_tab(
    report: dict[str, Any] | None, bundle: ResultsBundle, filters: Filters
) -> None:
    if not report:
        empty_state(
            "biais de verbosité",
            "Générez-le avec `python -m src.reliability.verbosity_bias "
            f"--run-dir {bundle.root}`. "
            f"Rapport attendu : `{bundle.root}/reports/verbosity_bias.json`.",
        )
        return
    within = report.get("within_question", {}).get("overall_score", {})
    glob = report.get("global", {}).get("overall_score", {})
    pairwise = report.get("pairwise", {})
    cols = st.columns(3)
    cols[0].metric(
        "ρ longueur/score (intra-question)",
        _num(within.get("rho")),
        help="Indicateur principal ; 0 sans biais",
    )
    cols[1].metric("ρ longueur/score (global)", _num(glob.get("rho")))
    cols[2].metric(
        "Victoires de la réponse la plus longue",
        _pct(pairwise.get("rate")),
        help="50 % sans biais (pairwise)",
    )
    effect = report.get("effect_size", {})
    st.caption(
        f"Intra-question : n = {within.get('n')} ({within.get('questions')} questions) · "
        f"écart moyen plus longue − plus courte : {_num(effect.get('mean_diff'), 2)} pt · "
        f"pairwise : n = {pairwise.get('n')}, IC95 {_ci(pairwise.get('ci95'))}"
    )
    per_model = report.get("per_model", {})
    if per_model:
        _table(
            pd.DataFrame(
                [
                    {
                        "model": m,
                        "n": v["n"],
                        "longueur moyenne": v["mean_length"],
                        "score moyen": v["mean_overall_score"],
                        "ρ": v["length_vs_overall"]["rho"],
                    }
                    for m, v in per_model.items()
                ]
            )
        )

    responses = _successful(apply_filters(bundle.responses, **filters.as_kwargs()))
    evaluations = _successful(apply_filters(bundle.evaluations, **filters.as_kwargs()))
    if not responses.empty and not evaluations.empty and "overall_score" in evaluations:
        length = responses.copy()
        if "output_tokens" in length and length["output_tokens"].notna().any():
            length["longueur"] = length["output_tokens"]
        else:
            length["longueur"] = (
                length["response"].fillna("").astype(str).str.split().str.len()
            )
        merged = length[["question_id", "model", "longueur"]].merge(
            evaluations[["question_id", "model", "overall_score"]],
            on=["question_id", "model"],
        )
        if not merged.empty:
            _chart(
                px.scatter(
                    merged,
                    x="longueur",
                    y="overall_score",
                    color="model",
                    hover_data=["question_id"],
                    title="Longueur de la réponse vs score du juge (filtres appliqués)",
                )
            )


def _consistency_tab(report: dict[str, Any] | None, run_dir: str) -> None:
    if not report:
        empty_state(
            "cohérence",
            f"Lancez `python scripts/run_consistency.py --run-dir {run_dir}` puis "
            f"`python -m src.reliability.consistency --run-dir {run_dir}`. "
            "Un run normal du juge n'a qu'une évaluation par réponse : la cohérence "
            "demande des évaluations répétées.",
        )
        return
    icc = report.get("icc_overall_score", {})
    glob = report.get("global", {})
    overall = glob.get("overall_score", {})
    cols = st.columns(3)
    cols[0].metric(
        "ICC(1,1) overall_score",
        _num(icc.get("value")),
        help=f"{icc.get('items')} réponses, k = {icc.get('k')}",
    )
    cols[1].metric("Accord exact (overall)", _pct(overall.get("exact_match_rate")))
    cols[2].metric(
        "Réponses instables",
        f"{glob.get('unstable_items', 0)} / {glob.get('items', 0)}",
    )
    if not report.get("summary", {}).get("fixed_params", True):
        st.warning(
            "Les répétitions n'utilisent pas toutes les mêmes paramètres du juge."
        )
    rows = [{"critère": t, **v} for t, v in glob.items() if isinstance(v, dict)]
    if rows:
        _table(pd.DataFrame(rows))
    unstable = report.get("unstable_items", [])
    if unstable:
        with st.expander(f"Réponses instables ({len(unstable)})"):
            _table(pd.DataFrame(unstable))


# Erreurs levées par un onglet quand un rapport JSON valide n'a pas la forme
# attendue (clé absente, mauvais type, valeur non numérique...).
REPORT_SHAPE_ERRORS = (KeyError, TypeError, AttributeError, ValueError, IndexError)


def _render_report(name: str, render: Callable[..., None], *args: Any) -> None:
    """Affiche un onglet ; un rapport incomplet donne un avertissement, pas un crash."""
    try:
        render(*args)
    except REPORT_SHAPE_ERRORS as exc:
        st.warning(
            f"Rapport `{name}.json` incomplet ou mal formé "
            f"({type(exc).__name__} : {exc}). Régénérez-le avec "
            f"`python -m src.reliability.{name} --run-dir <run-dir>`."
        )


def reliability(bundle: ResultsBundle, filters: Filters) -> None:
    st.header("Fiabilité du juge")
    st.caption(
        f"Les rapports sont précalculés par `src/reliability/` sur tout le run "
        f"(`{bundle.root}/reports/`) ; les filtres de la barre latérale ne "
        "s'appliquent qu'au nuage de points de verbosité."
    )
    reports = bundle.reports
    tabs = st.tabs(
        ["Accord humain/juge", "Biais de position", "Biais de verbosité", "Cohérence"]
    )
    with tabs[0]:
        _render_report(
            "human_agreement",
            _agreement_tab,
            reports.get("human_agreement"),
            bundle.root,
        )
    with tabs[1]:
        _render_report(
            "position_bias", _position_tab, reports.get("position_bias"), bundle.root
        )
    with tabs[2]:
        _render_report(
            "verbosity_bias",
            _verbosity_tab,
            reports.get("verbosity_bias"),
            bundle,
            filters,
        )
    with tabs[3]:
        _render_report(
            "consistency", _consistency_tab, reports.get("consistency"), bundle.root
        )


def ranking(bundle: ResultsBundle, filters: Filters) -> None:
    st.header("Classement")
    if not bundle.ranking.empty:
        st.caption(
            f"Classement persistant : `{', '.join(bundle.files.get('rankings', []))}` "
            "(non filtré, identique au fichier)."
        )
        leaderboard = (
            bundle.ranking.sort_values("rank")
            if "rank" in bundle.ranking
            else (bundle.ranking)
        )
        _table(leaderboard)
        if {"model", "wins", "losses", "ties"} <= set(leaderboard.columns):
            _chart(
                px.bar(
                    leaderboard,
                    x="model",
                    y=["wins", "ties", "losses"],
                    title="Victoires / égalités / défaites",
                )
            )
        if not bundle.head_to_head.empty:
            st.subheader("Face-à-face")
            _table(bundle.head_to_head)
        return

    pairwise = apply_filters(bundle.pairwise, **filters.as_kwargs())
    computed = ranking_from_pairwise(pairwise)
    if computed.empty:
        empty_state(
            "classement",
            f"Aucun fichier `{bundle.root}/rankings/ranking_*.json` (save_ranking) ni "
            "résultat pairwise réussi pour ces filtres.",
        )
        return
    st.caption(
        "Calculé à partir des résultats pairwise filtrés (deux ordres fusionnés)."
    )
    _table(computed)
    _chart(
        px.bar(
            computed,
            x="model",
            y=["wins", "ties", "losses"],
            title="Victoires / égalités / défaites",
        )
    )


SECTIONS: dict[str, Callable[[ResultsBundle, Filters], None]] = {
    "Vue d'ensemble": overview,
    "Comparaison des modèles": model_comparison,
    "Détails": details,
    "Fiabilité du juge": reliability,
    "Classement": ranking,
    "Test en direct": live_test,
}
