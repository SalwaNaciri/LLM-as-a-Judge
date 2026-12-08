"""Comparaison par paires (pairwise) des réponses de plusieurs modèles.

Le juge reçoit deux réponses présentées comme « A » et « B » et doit désigner
la meilleure (ou une égalité). L'ordre est tiré au hasard avec une graine
fixe, et l'ordre inverse peut être exécuté en plus pour mesurer le position
bias. Pour chaque comparaison, on enregistre la position réelle de chaque
modèle afin de pouvoir interpréter le résultat sans ambiguïté.
"""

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
    _questions_by_id,
    normalize_response_record,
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


def _answers_from_input(answers: Any, question_id: Any) -> dict[str, str]:
    """Construit le dictionnaire modèle -> texte, quel que soit le format reçu.

    `answers` peut être un dict {modèle: texte} (contrat historique) ou une
    séquence d'enregistrements de réponse du runner. Dans ce dernier cas, chaque
    enregistrement est normalisé via `normalize_response_record` (mêmes formats
    que `evaluate_file`) et seules les réponses réussies, non vides et de la
    question demandée sont conservées.
    """
    if isinstance(answers, dict):
        return dict(answers)

    result: dict[str, str] = {}
    for raw in answers:
        record = normalize_response_record(raw)
        if record["question_id"] is None:
            continue
        if question_id is not None and str(record["question_id"]) != str(question_id):
            continue
        text = record["response"]
        if (
            record["status"] != "success"
            or not isinstance(text, str)
            or not text.strip()
        ):
            continue
        result[record["model"]] = text
    return result


def run_pairwise(
    question: str | None = None,
    reference_answer: str | None = None,
    answers: dict[str, str] | Sequence[dict[str, Any]] | None = None,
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

    answers associe chaque nom de modèle à sa réponse (dict {modèle: texte}),
    ou bien est une séquence d'enregistrements de réponse du runner, acceptés
    avec les mêmes noms de champs que `evaluate_file` (`response`/`content`,
    `status` facultatif, ...). Dans ce second cas, `models` peut être omis : il
    est déduit des réponses réussies. L'ordre est inversé par défaut
    (include_reversed=True) afin de mesurer le position bias : chaque paire
    produit alors deux enregistrements, l'un normal et l'autre inversé.

    La question peut être fournie directement (`question` + `reference_answer`)
    ou via `questions`, qui accepte les mêmes formats que `evaluate_file` (liste,
    dict indexé par id, dict {"metadata": ..., "questions": [...]} ou chemin de
    fichier JSON). Dans ce cas, la question est retrouvée via `question_id`, et
    `language`, `question_type`, `choices` et `correct_choice_index` en sont
    extraits. Les résultats sont écrits dans `output_path` (par défaut
    results/pairwise/pairwise_<stem>.json) et aussi retournés.
    """
    if answers is None or client is None:
        raise ValueError("answers et client sont requis")

    answer_map = _answers_from_input(answers, question_id)

    if models is None:
        models = list(answer_map)

    if not models:
        raise ValueError("models est requis (liste des modèles à comparer)")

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
        if model not in answer_map
        or not isinstance(answer_map[model], str)
        or not answer_map[model].strip()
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
            answer_map[first],
            second,
            answer_map[second],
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


def rank_models(
    comparisons: Sequence[dict[str, Any]], models: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """Classe les modèles par victoires, puis défaites, puis égalités.

    Seules les comparaisons réussies (status="success") sont comptées.
    `points` vaut 1 par victoire et 0.5 par égalité. Les modèles fournis
    mais sans comparaison apparaissent avec des compteurs à zéro.
    """
    stats: dict[str, dict[str, Any]] = {}

    def ensure(model: str) -> None:
        if model not in stats:
            stats[model] = {"model": model, "wins": 0, "losses": 0, "ties": 0}

    for model in models or []:
        ensure(model)

    for comparison in comparisons:
        if comparison.get("status") != "success":
            continue

        pair = comparison.get("pair") or list((comparison.get("positions") or {}).keys())
        if len(pair) != 2:
            continue

        model_1, model_2 = pair
        ensure(model_1)
        ensure(model_2)

        winner_position = comparison.get("winner_position")
        if winner_position == "tie":
            stats[model_1]["ties"] += 1
            stats[model_2]["ties"] += 1
            continue

        winner_model = comparison.get("winner_model")
        if winner_model is None:
            # Repli : retrouve le modèle à partir de sa position affichée.
            winner_model = (comparison.get("positions") or {}).get(winner_position)

        if winner_model == model_1:
            stats[model_1]["wins"] += 1
            stats[model_2]["losses"] += 1
        elif winner_model == model_2:
            stats[model_2]["wins"] += 1
            stats[model_1]["losses"] += 1

    ranking = []
    for row in stats.values():
        row["comparisons"] = row["wins"] + row["losses"] + row["ties"]
        row["points"] = row["wins"] + 0.5 * row["ties"]
        ranking.append(row)

    # Victoires décroissantes, puis défaites croissantes, puis égalités décroissantes.
    ranking.sort(key=lambda row: (-row["wins"], row["losses"], -row["ties"], row["model"]))
    for position, row in enumerate(ranking, start=1):
        row["rank"] = position

    return ranking


__all__ = [
    "WINNER_VALUES",
    "compare_pair",
    "parse_pairwise_output",
    "rank_models",
    "run_pairwise",
]
