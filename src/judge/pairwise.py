"""Comparaison par paires (pairwise) des réponses de plusieurs modèles.

Le juge reçoit deux réponses présentées comme « A » et « B » et doit désigner
la meilleure (ou une égalité). L'ordre est tiré au hasard avec une graine
fixe, et l'ordre inverse peut être exécuté en plus pour mesurer le position
bias. Pour chaque comparaison, on enregistre la position réelle de chaque
modèle afin de pouvoir interpréter le résultat sans ambiguïté.
"""

import csv
import json
import random
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

from .evaluator import (
    JudgeClient,
    JudgeConfig,
    JudgeResponseError,
    _extract_json_object,
    _load_json,
    _questions_by_id,
)
from .prompts import PAIRWISE_PROMPT_VERSION, build_pairwise_prompt

WINNER_VALUES = ("A", "B", "tie")


def parse_pairwise_output(raw: str) -> dict[str, str]:
    """Valide la sortie JSON du juge pairwise.

    Le champ winner doit valoir exactement "A", "B" ou "tie", et la
    justification doit être un texte non vide.
    """
    payload = _extract_json_object(raw)

    winner = payload.get("winner")
    if winner not in WINNER_VALUES:
        raise JudgeResponseError('winner doit valoir "A", "B" ou "tie"')

    justification = payload.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        raise JudgeResponseError("justification absente ou vide")

    return {"winner": winner, "justification": justification.strip()}


def compare_pair(
    question: str,
    reference_answer: str,
    model_a: str,
    answer_a: str,
    model_b: str,
    answer_b: str,
    client: JudgeClient,
    *,
    question_id: Any,
    config: JudgeConfig | None = None,
    language: str | None = None,
    question_type: str | None = None,
    choices: list[str] | None = None,
    correct_choice_index: int | None = None,
) -> dict[str, Any]:
    """Compare deux réponses avec un ordre imposé.

    model_a est le modèle affiché en position A, model_b celui affiché en
    position B. Le résultat contient `positions` (modèle -> "A" ou "B") et
    `winner_model` (nom du modèle gagnant, ou None en cas d'égalité).
    """
    if model_a == model_b:
        raise ValueError("les deux modèles comparés doivent être différents")

    config = config or JudgeConfig()
    prompt = build_pairwise_prompt(
        question,
        reference_answer,
        answer_a,
        answer_b,
        language=language,
        choices=choices,
        correct_choice_index=correct_choice_index,
    )

    result: dict[str, Any] = {
        "question_id": question_id,
        "models": [model_a, model_b],
        "model_a": model_a,
        "model_b": model_b,
        "order": [model_a, model_b],
        "positions": {model_a: "A", model_b: "B"},
        "winner_position": None,
        "winner_model": None,
        "winner": None,
        "reversed": False,
        "agrees": None,
        "justification": None,
        "language": language,
        "question_type": question_type,
        "judge_version": config.judge_version,
        "prompt_version": PAIRWISE_PROMPT_VERSION,
        "judge_params": config.as_dict(),
        "status": "error",
        "attempts": 0,
        "error": None,
    }

    last_error: str | None = None
    # max_retries relances => max_retries + 1 tentatives au total.
    for attempt in range(1, config.max_retries + 2):
        result["attempts"] = attempt
        try:
            raw = client.complete(
                prompt, temperature=config.temperature, max_tokens=config.max_tokens
            )
            parsed = parse_pairwise_output(raw)
        except JudgeResponseError as exc:
            last_error = str(exc)
            continue
        # Volontaire : toute erreur du client juge (réseau, quota, auth) doit
        # devenir un résultat status="error" sans interrompre l'évaluation.
        except Exception as exc:  # noqa: BLE001
            last_error = f"erreur du client juge : {exc}"
            break

        result["winner_position"] = parsed["winner"]
        result["justification"] = parsed["justification"]
        if parsed["winner"] == "A":
            result["winner_model"] = model_a
        elif parsed["winner"] == "B":
            result["winner_model"] = model_b
        result["winner"] = result["winner_model"] or "tie"
        result["status"] = "success"
        result["error"] = None
        return result

    result["error"] = last_error or "échec inconnu du juge"
    return result


def _pair_orders(
    models: Sequence[str], seed: int, question_id: Any, include_reversed: bool
) -> list[tuple[str, str, str, str, bool]]:
    """Prépare les comparaisons à exécuter.

    Retourne des tuples (modèle_1, modèle_2, affiché_en_A, affiché_en_B,
    ordre_inversé). L'ordre de chaque paire est tiré avec une graine qui
    dépend de la question : reproductible, mais différent d'une question à
    l'autre. Si include_reversed est vrai, la même paire est aussi évaluée
    dans l'ordre opposé.
    """
    rng = random.Random(f"{seed}-{question_id}")
    schedule: list[tuple[str, str, str, str, bool]] = []

    for model_1, model_2 in combinations(models, 2):
        # Tirage reproductible : on échange ou non les deux positions.
        if rng.random() < 0.5:
            first, second = model_2, model_1
        else:
            first, second = model_1, model_2

        schedule.append((model_1, model_2, first, second, False))
        if include_reversed:
            schedule.append((model_1, model_2, second, first, True))

    return schedule


def _apply_agreement(comparisons: list[dict[str, Any]]) -> None:
    """Ajoute le drapeau `agrees` en comparant les verdicts normal et inversé.

    Pour chaque paire de modèles, si les deux exécutions (ordre normal et ordre
    inversé) ont réussi, `agrees` vaut True lorsque les deux verdicts désignent
    le même modèle gagnant ou sont tous deux une égalité. Sinon il vaut False.
    Si l'une des deux exécutions manque ou échoue, `agrees` reste None.
    """
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for result in comparisons:
        key = tuple(sorted(result["pair"]))
        slot = "reversed" if result.get("reversed") else "normal"
        grouped.setdefault(key, {})[slot] = result

    for runs in grouped.values():
        normal = runs.get("normal")
        inverted = runs.get("reversed")
        agrees: bool | None = None
        if (
            normal is not None
            and inverted is not None
            and normal["status"] == "success"
            and inverted["status"] == "success"
        ):
            agrees = normal.get("winner") == inverted.get("winner")
        for run in runs.values():
            run["agrees"] = agrees


def run_pairwise(
    question: str | None = None,
    reference_answer: str | None = None,
    answers: dict[str, str] | None = None,
    models: Sequence[str] | None = None,
    client: JudgeClient | None = None,
    *,
    question_id: Any,
    config: JudgeConfig | None = None,
    seed: int = 42,
    include_reversed: bool = True,
    language: str | None = None,
    question_type: str | None = None,
    choices: list[str] | None = None,
    correct_choice_index: int | None = None,
    questions: Any | None = None,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Exécute les comparaisons de toutes les paires de modèles et les sauvegarde.

    answers associe chaque nom de modèle à sa réponse. L'ordre est inversé par
    défaut (include_reversed=True) afin de mesurer le position bias : chaque
    paire produit alors deux enregistrements, l'un normal et l'autre inversé.

    La question peut être fournie directement (`question` + `reference_answer`)
    ou via `questions`, qui accepte les mêmes formats que `evaluate_file` (liste,
    dict indexé par id, dict {"metadata": ..., "questions": [...]} ou chemin de
    fichier JSON). Dans ce cas, la question est retrouvée via `question_id`, et
    `language`, `question_type`, `choices` et `correct_choice_index` en sont
    extraits. Les résultats sont écrits dans `output_path` (par défaut
    results/pairwise/pairwise_<stem>.json) et aussi retournés.
    """
    if answers is None or models is None or client is None:
        raise ValueError("answers, models et client sont requis")

    if questions is not None:
        records = _questions_by_id(questions)
        record = records.get(str(question_id))
        if record is None:
            raise ValueError(f"question introuvable pour question_id={question_id!r}")
        question = record.get("question")
        reference_answer = record.get("reference_answer")
        if record.get("language") is not None:
            language = record["language"]
        if record.get("question_type") is not None:
            question_type = record["question_type"]
        if record.get("choices") is not None:
            choices = record["choices"]
        if record.get("correct_choice_index") is not None:
            correct_choice_index = record["correct_choice_index"]

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question est requise (chaîne ou via questions=...)")
    if not isinstance(reference_answer, str) or not reference_answer.strip():
        raise ValueError("reference_answer est requise (chaîne ou via questions=...)")

    config = config or JudgeConfig()

    missing = [
        model
        for model in models
        if model not in answers or not isinstance(answers[model], str) or not answers[model].strip()
    ]
    if missing:
        raise ValueError(f"réponses manquantes ou vides pour : {', '.join(missing)}")

    comparisons: list[dict[str, Any]] = []
    for model_1, model_2, first, second, reversed_order in _pair_orders(
        models, seed, question_id, include_reversed
    ):
        result = compare_pair(
            question,
            reference_answer,
            first,
            answers[first],
            second,
            answers[second],
            client,
            question_id=question_id,
            config=config,
            language=language,
            question_type=question_type,
            choices=choices,
            correct_choice_index=correct_choice_index,
        )
        result["pair"] = [model_1, model_2]
        result["reversed"] = reversed_order
        comparisons.append(result)

    _apply_agreement(comparisons)

    if output_path is None:
        if isinstance(questions, (str, Path)):
            stem = Path(questions).stem
        else:
            stem = str(question_id)
        output_path = Path("results/pairwise") / f"pairwise_{stem}.json"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(comparisons, handle, ensure_ascii=False, indent=2)

    return comparisons


def _winner_of(comparison: dict[str, Any]) -> str:
    """Retourne le gagnant d'une comparaison réussie ("tie" ou nom de modèle)."""
    winner_model = comparison.get("winner_model")
    if winner_model:
        return winner_model
    winner_position = comparison.get("winner_position")
    if winner_position == "tie":
        return "tie"
    if winner_position is not None:
        model = (comparison.get("positions") or {}).get(winner_position)
        if model:
            return model
    return "tie"


def _comparison_outcomes(
    comparisons: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Réduit chaque paire (question, modèles) à UN seul verdict.

    Les deux exécutions d'une même paire (ordre normal et ordre inversé) ne
    comptent donc qu'une seule fois. Règles :
    - les deux réussissent et désignent le même gagnant -> ce verdict ;
    - les deux réussissent mais divergent (position bias) -> égalité, marquée
      `inconsistent=True` ;
    - une seule réussit -> ce verdict, marqué `kind="single_run"` ;
    - aucune ne réussit -> la paire est ignorée.

    Chaque résultat contient `models` (paire triée), `winner` ("tie" ou nom de
    modèle), `kind` ("agreement", "inconsistent" ou "single_run") et
    `inconsistent`.
    """
    groups: dict[tuple[str, tuple[str, str]], dict[str, list[dict[str, Any]]]] = {}
    for comparison in comparisons:
        if comparison.get("status") != "success":
            continue
        pair = comparison.get("pair") or list(
            (comparison.get("positions") or {}).keys()
        )
        if len(pair) != 2:
            continue
        key = (str(comparison.get("question_id")), tuple(sorted(pair)))
        slot = "reversed" if comparison.get("reversed") else "normal"
        groups.setdefault(key, {"normal": [], "reversed": []})[slot].append(
            comparison
        )

    outcomes: list[dict[str, Any]] = []
    for (_, pair), runs in groups.items():
        normal = runs["normal"][0] if runs["normal"] else None
        inverted = runs["reversed"][0] if runs["reversed"] else None

        if normal is not None and inverted is not None:
            normal_winner = _winner_of(normal)
            inverted_winner = _winner_of(inverted)
            if normal_winner == inverted_winner:
                winner = normal_winner
                kind = "agreement"
                inconsistent = False
            else:
                winner = "tie"
                kind = "inconsistent"
                inconsistent = True
        elif normal is not None or inverted is not None:
            winner = _winner_of(normal if normal is not None else inverted)
            kind = "single_run"
            inconsistent = False
        else:
            continue

        outcomes.append(
            {
                "models": list(pair),
                "winner": winner,
                "kind": kind,
                "inconsistent": inconsistent,
            }
        )

    return outcomes


def _head_to_head(
    comparisons: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Construit une petite table tête-à-tête à partir des verdicts uniques."""
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for outcome in _comparison_outcomes(comparisons):
        model_1, model_2 = outcome["models"]
        row = table.setdefault(
            (model_1, model_2),
            {
                "model_a": model_1,
                "model_b": model_2,
                "model_a_wins": 0,
                "model_b_wins": 0,
                "ties": 0,
                "inconsistent": 0,
            },
        )
        winner = outcome["winner"]
        if winner == "tie":
            row["ties"] += 1
        elif winner == model_1:
            row["model_a_wins"] += 1
        else:
            row["model_b_wins"] += 1
        if outcome["inconsistent"]:
            row["inconsistent"] += 1

    rows = list(table.values())
    for row in rows:
        row["comparisons"] = (
            row["model_a_wins"] + row["model_b_wins"] + row["ties"]
        )
    rows.sort(key=lambda row: (row["model_a"], row["model_b"]))
    return rows


def rank_models(
    comparisons: Sequence[dict[str, Any]], models: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """Classe les modèles par victoires, puis défaites, puis égalités.

    Chaque paire (question, modèles) ne compte qu'une fois, même si elle a été
    évaluée dans les deux ordres : les exécutions normales et inversées sont
    fusionnées par `_comparison_outcomes`. Un désaccord entre les deux ordres
    compte comme une égalité et incrémente `inconsistent_comparisons`.

    `points` vaut 1 par victoire et 0.5 par égalité. Les modèles fournis mais
    sans comparaison apparaissent avec des compteurs à zéro. Le classement est
    déterministe (victoires, puis défaites, puis égalités, puis nom).
    """
    stats: dict[str, dict[str, Any]] = {}

    def ensure(model: str) -> None:
        if model not in stats:
            stats[model] = {
                "model": model,
                "wins": 0,
                "losses": 0,
                "ties": 0,
                "inconsistent_comparisons": 0,
            }

    for model in models or []:
        ensure(model)

    for outcome in _comparison_outcomes(comparisons):
        model_1, model_2 = outcome["models"]
        ensure(model_1)
        ensure(model_2)

        winner = outcome["winner"]
        if winner == "tie":
            stats[model_1]["ties"] += 1
            stats[model_2]["ties"] += 1
        elif winner == model_1:
            stats[model_1]["wins"] += 1
            stats[model_2]["losses"] += 1
        elif winner == model_2:
            stats[model_2]["wins"] += 1
            stats[model_1]["losses"] += 1

        if outcome["inconsistent"]:
            stats[model_1]["inconsistent_comparisons"] += 1
            stats[model_2]["inconsistent_comparisons"] += 1

    ranking = []
    for row in stats.values():
        row["comparisons"] = row["wins"] + row["losses"] + row["ties"]
        row["points"] = row["wins"] + 0.5 * row["ties"]
        ranking.append(row)

    # Victoires décroissantes, puis défaites croissantes, puis égalités
    # décroissantes, puis nom pour un ordre déterministe.
    ranking.sort(
        key=lambda row: (-row["wins"], row["losses"], -row["ties"], row["model"])
    )
    for position, row in enumerate(ranking, start=1):
        row["rank"] = position

    return ranking


RANKING_FIELDS = (
    "model",
    "wins",
    "losses",
    "ties",
    "inconsistent_comparisons",
    "comparisons",
    "points",
    "rank",
)


def _write_ranking_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    """Écrit les lignes du classement dans un CSV (une ligne par modèle)."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RANKING_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in RANKING_FIELDS})


def save_ranking(
    pairwise_path: str | Path,
    *,
    models: Sequence[str] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Lit un fichier de résultats pairwise et persiste le classement.

    Le JSON de sortie contient `ranking` (une ligne par modèle) et
    `head_to_head` (une ligne par paire de modèles). Un CSV avec les mêmes
    lignes que `ranking` est écrit à côté. Par défaut, les fichiers vont dans
    results/rankings/ranking_<stem>.json (et .csv). Retourne les chemins et les
    données produites.
    """
    comparisons = _load_json(pairwise_path)
    if not isinstance(comparisons, list):
        raise TypeError("le fichier pairwise doit contenir une liste JSON")

    ranking = rank_models(comparisons, models)
    head_to_head = _head_to_head(comparisons)

    if output_path is None:
        output_path = (
            Path("results/rankings") / f"ranking_{Path(pairwise_path).stem}.json"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {"ranking": ranking, "head_to_head": head_to_head}
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    csv_path = output_path.with_suffix(".csv")
    _write_ranking_csv(ranking, csv_path)

    return {
        "json_path": str(output_path),
        "csv_path": str(csv_path),
        "ranking": ranking,
        "head_to_head": head_to_head,
    }


__all__ = [
    "WINNER_VALUES",
    "compare_pair",
    "parse_pairwise_output",
    "rank_models",
    "run_pairwise",
    "save_ranking",
]
