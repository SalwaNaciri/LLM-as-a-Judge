"""Évaluateur du juge LLM.

Ce module contient le socle du juge : une interface de client injectable,
la validation stricte de la sortie JSON du juge et l'orchestration des
évaluations. Il ne fait aucun appel API réel : le client est fourni par
l'appelant (voir la classe abstraite JudgeClient).
"""

import json
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .prompts import JUDGE_PROMPT_VERSION, build_scoring_prompt

# Critères notés par le juge, dans l'ordre du contrat de données.
SCORE_KEYS = ("accuracy", "relevance", "completeness", "clarity", "instruction_following")
SCORE_MIN = 1
SCORE_MAX = 5

# Nombre de relances autorisées quand la sortie du juge est invalide.
DEFAULT_MAX_RETRIES = 2


class JudgeResponseError(ValueError):
    """Erreur levée quand la sortie du juge n'est pas un JSON conforme."""


class JudgeClient(ABC):
    """Interface minimale d'un client de modèle juge.

    Le membre A fournira plus tard un adaptateur basé sur LLMClient ; en
    attendant, ce module ne dépend que de cette petite interface.
    """

    @abstractmethod
    def complete(self, prompt: str, **params: Any) -> str:
        """Envoie un prompt au modèle juge et retourne sa réponse brute.

        Les paramètres de génération (temperature, max_tokens, ...) sont
        transmis par l'évaluateur et doivent être réellement appliqués par
        le client, pour que les paramètres enregistrés soient ceux utilisés.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class JudgeConfig:
    """Paramètres du juge, enregistrés dans chaque résultat pour la reproductibilité."""

    model: str = "unknown"
    temperature: float = 0.0
    max_tokens: int = 1024
    judge_version: str = "judge-v1"
    max_retries: int = DEFAULT_MAX_RETRIES

    def as_dict(self) -> dict[str, Any]:
        """Retourne les paramètres sous forme de dictionnaire sérialisable en JSON."""
        return asdict(self)


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Extrait le premier objet JSON d'une réponse brute du juge.

    Tolère d'éventuelles balises Markdown autour du JSON, mais n'assouplit
    pas la validation des valeurs : elle est faite par parse_judge_output.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise JudgeResponseError("réponse vide ou non textuelle")

    text = raw.strip()

    # Retire un éventuel bloc de code Markdown ```json ... ```.
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    start = text.find("{")
    if start == -1:
        raise JudgeResponseError("aucun objet JSON trouvé dans la réponse")

    try:
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise JudgeResponseError(f"JSON invalide : {exc.msg}") from exc

    if not isinstance(payload, dict):
        raise JudgeResponseError("le JSON retourné n'est pas un objet")

    return payload


def parse_judge_output(raw: str) -> dict[str, Any]:
    """Valide strictement la sortie du juge et retourne les champs utiles.

    Règles :
    - les 5 critères et la justification doivent être présents ;
    - chaque score doit être un entier (les booléens et décimaux sont refusés)
      compris entre 1 et 5 ;
    - les éventuelles clés supplémentaires sont ignorées.
    """
    payload = _extract_json_object(raw)

    missing = [key for key in SCORE_KEYS if key not in payload]
    if missing:
        raise JudgeResponseError(f"clés manquantes : {', '.join(missing)}")

    justification = payload.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        raise JudgeResponseError("justification absente ou vide")

    scores: dict[str, int] = {}
    for key in SCORE_KEYS:
        value = payload[key]
        # type(value) is int exclut les booléens (True est un int en Python).
        if type(value) is not int:
            raise JudgeResponseError(f"{key} doit être un entier, reçu : {value!r}")
        if not SCORE_MIN <= value <= SCORE_MAX:
            raise JudgeResponseError(
                f"{key} hors bornes ({value}), attendu entre {SCORE_MIN} et {SCORE_MAX}"
            )
        scores[key] = value

    result = dict(scores)
    result["justification"] = justification.strip()
    return result


def _base_result(
    question_id: Any,
    model: str,
    config: JudgeConfig,
    *,
    language: str | None = None,
    question_type: str | None = None,
) -> dict[str, Any]:
    """Construit un résultat vide conforme au contrat, avec les métadonnées du juge."""
    result: dict[str, Any] = {
        "question_id": question_id,
        "model": model,
        "language": language,
        "question_type": question_type,
        **{key: None for key in SCORE_KEYS},
        "overall_score": None,
        "justification": None,
        "judge_version": config.judge_version,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "judge_params": config.as_dict(),
        "status": "error",
        "attempts": 0,
        "error": None,
    }
    return result


def evaluate_answer(
    question: str,
    reference_answer: str,
    candidate_answer: str,
    client: JudgeClient,
    *,
    question_id: Any,
    model: str,
    config: JudgeConfig | None = None,
    language: str | None = None,
    question_type: str | None = None,
    choices: list[str] | None = None,
    correct_choice_index: int | None = None,
) -> dict[str, Any]:
    """Évalue une réponse candidate et retourne un dictionnaire conforme au contrat.

    overall_score est toujours calculé ici comme la moyenne des 5 scores ; il
    n'est jamais demandé au juge. En cas d'échec après les relances autorisées,
    un résultat avec status="error" est retourné (aucune exception n'est levée).
    """
    config = config or JudgeConfig()
    prompt = build_scoring_prompt(
        question,
        reference_answer,
        candidate_answer,
        language=language,
        choices=choices,
        correct_choice_index=correct_choice_index,
    )
    result = _base_result(
        question_id,
        model,
        config,
        language=language,
        question_type=question_type,
    )

    last_error: str | None = None
    # max_retries relances => max_retries + 1 tentatives au total.
    for attempt in range(1, config.max_retries + 2):
        result["attempts"] = attempt
        try:
            raw = client.complete(
                prompt, temperature=config.temperature, max_tokens=config.max_tokens
            )
            parsed = parse_judge_output(raw)
        except JudgeResponseError as exc:
            last_error = str(exc)
            continue
        # Volontaire : toute erreur du client juge (réseau, quota, auth) doit
        # devenir un résultat status="error" sans interrompre l'évaluation.
        except Exception as exc:  # noqa: BLE001
            last_error = f"erreur du client juge : {exc}"
            break

        result.update(parsed)
        result["overall_score"] = round(
            sum(parsed[key] for key in SCORE_KEYS) / len(SCORE_KEYS), 2
        )
        result["status"] = "success"
        result["error"] = None
        return result

    result["error"] = last_error or "échec inconnu du juge"
    return result


def _load_json(path: str | Path) -> Any:
    """Charge un fichier JSON UTF-8."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


OPTIONAL_QUESTION_FIELDS = (
    "language",
    "category",
    "question_type",
    "choices",
    "correct_choice_index",
)


def _normalize_question(item: dict[str, Any]) -> dict[str, Any]:
    """Copie la question en garantissant les champs optionnels (valeur None par défaut)."""
    record = dict(item)
    for key in OPTIONAL_QUESTION_FIELDS:
        record.setdefault(key, None)
    return record


def _questions_by_id(questions: Any) -> dict[str, dict[str, Any]]:
    """Normalise les questions en un dictionnaire id -> question.

    Accepte un chemin de fichier JSON, une liste de questions, un dict
    {"metadata": ..., "questions": [...]} (format benchmark.json) ou déjà un
    dictionnaire id -> question. Chaque question peut être identifiée par
    "id" ou "question_id" ; "id" a la priorité lorsque les deux existent.
    Les champs optionnels (language, category, question_type, choices,
    correct_choice_index) sont conservés s'ils sont présents.
    """
    data = _load_json(questions) if isinstance(questions, (str, Path)) else questions

    if isinstance(data, dict):
        # Format benchmark.json : {"metadata": ..., "questions": [...]}
        if isinstance(data.get("questions"), list):
            data = data["questions"]
        else:
            return {str(key): _normalize_question(value) for key, value in data.items()}

    records: dict[str, dict[str, Any]] = {}
    for item in data:
        if "id" in item:
            question_id = item["id"]
        elif "question_id" in item:
            question_id = item["question_id"]
        else:
            raise KeyError(
                "question sans identifiant : clé 'id' ou 'question_id' requise"
            )
        records[str(question_id)] = _normalize_question(item)
    return records


def normalize_response_record(record: dict[str, Any]) -> dict[str, Any]:
    """Normalise un enregistrement de réponse du runner vers le contrat du juge.

    Le contrat historique utilise `response`, `latency_s`, `input_tokens`,
    `output_tokens` et `status`. Les réponses construites par le runner via
    `LLMResponse` utilisent `content`, `latency_seconds`, `prompt_tokens` et
    `completion_tokens`, sans `status`. Les deux formats sont acceptés :

    - texte : `response`, sinon `content` ;
    - latence : `latency_s`, sinon `latency_seconds` ;
    - tokens : `input_tokens`/`output_tokens`, sinon
      `prompt_tokens`/`completion_tokens` ;
    - `status` absent : `success` si le texte est non vide et qu'aucune erreur
      n'est renseignée, sinon `error`.

    `question_id` n'est pas inventé : s'il manque, il reste `None` et
    l'appelant produit un résultat d'erreur explicite.
    """
    answer = record.get("response")
    if answer is None:
        answer = record.get("content")

    status = record.get("status")
    if status is None:
        has_answer = isinstance(answer, str) and bool(answer.strip())
        has_error = record.get("error") is not None
        status = "success" if has_answer and not has_error else "error"

    latency = record.get("latency_s")
    if latency is None:
        latency = record.get("latency_seconds")

    input_tokens = record.get("input_tokens")
    if input_tokens is None:
        input_tokens = record.get("prompt_tokens")

    output_tokens = record.get("output_tokens")
    if output_tokens is None:
        output_tokens = record.get("completion_tokens")

    return {
        "question_id": record.get("question_id"),
        "model": record.get("model", "unknown"),
        "response": answer,
        "status": status,
        "latency_s": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": record.get("cost_usd"),
        "error": record.get("error"),
    }


def evaluate_file(
    responses_path: str | Path,
    questions: Any,
    client: JudgeClient,
    *,
    config: JudgeConfig | None = None,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Évalue toutes les réponses d'un fichier et sauvegarde le résultat en JSON.

    questions peut être un chemin vers un fichier de questions, une liste de
    questions ou un dictionnaire id -> question. Par défaut, les évaluations
    sont écrites dans results/evaluations/evaluations_<nom_du_fichier>.json.
    Retourne la liste des évaluations.
    """
    config = config or JudgeConfig()
    responses = _load_json(responses_path)
    if not isinstance(responses, list):
        raise TypeError("le fichier de réponses doit contenir une liste JSON")

    questions_map = _questions_by_id(questions)
    evaluations: list[dict[str, Any]] = []

    for raw_response in responses:
        response = normalize_response_record(raw_response)
        question_id = response["question_id"]
        model = response["model"]
        question = (
            questions_map.get(str(question_id)) if question_id is not None else None
        )
        language = question.get("language") if question is not None else None
        question_type = question.get("question_type") if question is not None else None
        choices = question.get("choices") if question is not None else None
        correct_choice_index = (
            question.get("correct_choice_index") if question is not None else None
        )

        # Un identifiant manquant donne une erreur explicite, sans planter.
        if question_id is None:
            missing_id = _base_result(None, model, config)
            missing_id["error"] = (
                "question_id manquant dans l'enregistrement de réponse"
            )
            evaluations.append(missing_id)
            continue

        # Une réponse non exploitable ne doit pas être envoyée au juge.
        if response["status"] != "success":
            skipped = _base_result(
                question_id,
                model,
                config,
                language=language,
                question_type=question_type,
            )
            skipped["status"] = "skipped"
            skipped["error"] = f"réponse ignorée : status={response['status']!r}"
            evaluations.append(skipped)
            continue

        candidate_answer = response["response"]
        if not isinstance(candidate_answer, str) or not candidate_answer.strip():
            skipped = _base_result(
                question_id,
                model,
                config,
                language=language,
                question_type=question_type,
            )
            skipped["status"] = "skipped"
            skipped["error"] = "réponse ignorée : réponse candidate vide"
            evaluations.append(skipped)
            continue

        if question is None:
            missing = _base_result(
                question_id,
                model,
                config,
                language=language,
                question_type=question_type,
            )
            missing["attempts"] = 0
            missing["error"] = f"question introuvable pour question_id={question_id!r}"
            evaluations.append(missing)
            continue

        reference_answer = question.get("reference_answer")
        if not isinstance(reference_answer, str) or not reference_answer.strip():
            missing_reference = _base_result(
                question_id,
                model,
                config,
                language=language,
                question_type=question_type,
            )
            missing_reference["error"] = (
                "reference_answer manquante ou vide pour "
                f"question_id={question_id!r}"
            )
            evaluations.append(missing_reference)
            continue

        evaluations.append(
            evaluate_answer(
                question["question"],
                reference_answer,
                candidate_answer,
                client,
                question_id=question_id,
                model=model,
                config=config,
                language=language,
                question_type=question_type,
                choices=choices,
                correct_choice_index=correct_choice_index,
            )
        )

    if output_path is None:
        output_path = (
            Path("results/evaluations") / f"evaluations_{Path(responses_path).stem}.json"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(evaluations, handle, ensure_ascii=False, indent=2)

    return evaluations


__all__ = [
    "SCORE_KEYS",
    "SCORE_MAX",
    "SCORE_MIN",
    "JudgeClient",
    "JudgeConfig",
    "JudgeResponseError",
    "evaluate_answer",
    "evaluate_file",
    "normalize_response_record",
    "parse_judge_output",
]
