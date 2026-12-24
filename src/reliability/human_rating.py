"""Outil de notation humaine à l'aveugle (référence humaine pour la fiabilité du juge).

Étapes :
1. `select_sample` tire un échantillon reproductible de 30 questions, stratifié
   par catégorie et couvrant les deux types de questions ;
2. `build_rating_template` produit une grille de notation où le nom du modèle
   est caché (identifiant opaque `rating_id`) et une clé séparée
   rating_id -> (question_id, model). L'ordre est mélangé avec un sel aléatoire
   privé, stocké seulement dans la clé : la graine publique seule ne permet pas
   de retrouver le modèle d'une ligne ;
3. chaque correcteur remplit sa copie de la grille (5 critères notés de 1 à 5) ;
4. `validate_ratings` rejette les notes manquantes ou hors bornes et calcule la
   couverture par correcteur ;
5. `unblind_ratings` rattache chaque note à son modèle et produit des
   enregistrements au même format que les évaluations du juge.

Aucun appel API : ce module ne lit et n'écrit que des fichiers locaux.
"""

import csv
import json
import random
import re
import secrets
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.judge.evaluator import SCORE_KEYS, SCORE_MAX, SCORE_MIN, _questions_by_id

CRITERIA = SCORE_KEYS
DEFAULT_SAMPLE_SIZE = 30
DEFAULT_SEED = 42

# Colonnes de la grille remise aux correcteurs (aucune ne révèle le modèle).
TEMPLATE_COLUMNS = (
    "rating_id",
    "question_id",
    "language",
    "category",
    "question_type",
    "question",
    "choices",
    "reference_answer",
    "answer",
    *CRITERIA,
    "scorer",
    "notes",
)

# Schéma des notes humaines après levée de l'aveugle (aligné sur le juge).
RATING_FIELDS = (
    "question_id",
    "model",
    *CRITERIA,
    "overall_score",
    "scorer",
    "notes",
    "rating_id",
)


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(data: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    return path


# --------------------------------------------------------------------------
# 1. Échantillon
# --------------------------------------------------------------------------


def _allocate(group_sizes: dict[str, int], size: int) -> dict[str, int]:
    """Répartit `size` tirages entre les groupes : 1 par groupe, puis au prorata.

    Le reste est réparti par la méthode des plus forts restes, sans jamais
    dépasser la taille d'un groupe.
    """
    if size < len(group_sizes):
        raise ValueError(
            f"taille d'échantillon {size} inférieure au nombre de catégories "
            f"({len(group_sizes)}) : impossible de couvrir chaque catégorie"
        )
    if size > sum(group_sizes.values()):
        raise ValueError("taille d'échantillon supérieure au nombre de questions")

    allocation = {group: 1 for group in group_sizes}
    remaining = size - len(group_sizes)
    while remaining > 0:
        capacity = {g: group_sizes[g] - allocation[g] for g in group_sizes}
        total_capacity = sum(capacity.values())
        quotas = {g: remaining * capacity[g] / total_capacity for g in group_sizes}
        floors = {g: min(int(quotas[g]), capacity[g]) for g in group_sizes}
        for group, extra in floors.items():
            allocation[group] += extra
        remaining -= sum(floors.values())
        # Plus forts restes, départagés par nom de groupe pour rester déterministe.
        order = sorted(
            (g for g in group_sizes if group_sizes[g] > allocation[g]),
            key=lambda g: (-(quotas[g] - int(quotas[g])), g),
        )
        for group in order[:remaining]:
            allocation[group] += 1
        remaining -= min(remaining, len(order))
    return allocation


def select_sample(
    questions: Any,
    size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Tire un échantillon reproductible, stratifié par catégorie.

    Chaque catégorie reçoit au moins une question, le reste est réparti au
    prorata de la taille des catégories. Si un type de question présent dans le
    jeu de données manque dans l'échantillon, une question de ce type remplace
    une question de la catégorie la plus représentée. Le résultat est trié par
    question_id.
    """
    records = list(_questions_by_id(questions).items())
    by_category: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for question_id, record in records:
        by_category[str(record.get("category"))].append((question_id, record))

    rng = random.Random(seed)
    allocation = _allocate({c: len(items) for c, items in by_category.items()}, size)

    chosen: dict[str, dict[str, Any]] = {}
    for category in sorted(by_category):
        items = sorted(by_category[category], key=lambda item: item[0])
        for question_id, record in rng.sample(items, allocation[category]):
            chosen[question_id] = record

    all_types = {str(r.get("question_type")) for _, r in records}
    for question_type in sorted(all_types):
        if any(str(r.get("question_type")) == question_type for r in chosen.values()):
            continue
        candidates = sorted(
            qid for qid, r in records if str(r.get("question_type")) == question_type
        )
        counts = Counter(str(r.get("category")) for r in chosen.values())
        biggest = max(sorted(counts), key=lambda c: counts[c])
        removable = sorted(
            qid for qid, r in chosen.items() if str(r.get("category")) == biggest
        )
        del chosen[rng.choice(removable)]
        new_id = rng.choice(candidates)
        chosen[new_id] = dict(records)[new_id]

    return [
        {"question_id": qid, **{k: v for k, v in record.items() if k != "question_id"}}
        for qid, record in sorted(chosen.items())
    ]


def sample_manifest(
    sample: list[dict[str, Any]], *, seed: int, source: str | Path
) -> dict[str, Any]:
    """Décrit l'échantillon (graine, source, répartition) pour le rendre reproductible."""
    return {
        "source": str(Path(source).as_posix()),
        "seed": seed,
        "size": len(sample),
        "method": "stratified by category (>=1 per category, rest proportional), "
        "both question types guaranteed",
        "question_ids": [q["question_id"] for q in sample],
        "by_category": dict(sorted(Counter(q.get("category") for q in sample).items())),
        "by_question_type": dict(
            sorted(Counter(q.get("question_type") for q in sample).items())
        ),
        "by_language": dict(sorted(Counter(q.get("language") for q in sample).items())),
    }


# --------------------------------------------------------------------------
# 2. Grille de notation à l'aveugle
# --------------------------------------------------------------------------


def _format_choices(choices: Any) -> str:
    if not choices:
        return ""
    return "\n".join(
        f"{chr(ord('A') + i)}. {choice}" for i, choice in enumerate(choices)
    )


def new_salt() -> str:
    """Sel aléatoire privé pour le mélange de la grille (128 bits)."""
    return secrets.token_hex(16)


def build_rating_template(
    sample: list[dict[str, Any]],
    responses: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
    salt: str | None = None,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], list[str]]:
    """Construit la grille de notation et la clé de levée de l'aveugle.

    Seules les réponses `status == "success"` non vides des questions de
    l'échantillon sont retenues. Les lignes sont mélangées avec la graine ET un
    sel privé, puis numérotées R001, R002, ... La graine est publique (manifeste
    commité) : sans sel, n'importe qui pourrait refaire le mélange et retrouver
    le modèle de chaque ligne. Le sel reste donc dans la clé, jamais dans git.
    Sans `salt`, un sel aléatoire est tiré (ordre non reproductible) ; le même
    `salt` redonne le même ordre.

    Retourne (lignes de la grille, clé rating_id -> {question_id, model},
    question_ids de l'échantillon sans aucune réponse exploitable).
    """
    sample_by_id = {str(q["question_id"]): q for q in sample}
    pairs: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for response in responses:
        question_id = str(response.get("question_id"))
        model = str(response.get("model"))
        answer = response.get("response")
        if question_id not in sample_by_id or response.get("status") != "success":
            continue
        if (
            not isinstance(answer, str)
            or not answer.strip()
            or (question_id, model) in seen
        ):
            continue
        seen.add((question_id, model))
        pairs.append((question_id, model, answer))

    pairs.sort(key=lambda item: (item[0], item[1]))
    shuffle_salt = salt if salt is not None else new_salt()
    random.Random(f"{seed}:{shuffle_salt}").shuffle(pairs)

    rows: list[dict[str, str]] = []
    key: dict[str, dict[str, str]] = {}
    width = max(3, len(str(len(pairs))))
    for index, (question_id, model, answer) in enumerate(pairs, start=1):
        rating_id = f"R{index:0{width}d}"
        question = sample_by_id[question_id]
        row = {
            "rating_id": rating_id,
            "question_id": question_id,
            "language": question.get("language") or "",
            "category": question.get("category") or "",
            "question_type": question.get("question_type") or "",
            "question": question.get("question") or "",
            "choices": _format_choices(question.get("choices")),
            "reference_answer": question.get("reference_answer") or "",
            "answer": answer,
        }
        row.update({criterion: "" for criterion in CRITERIA})
        row.update({"scorer": "", "notes": ""})
        rows.append(row)
        key[rating_id] = {"question_id": question_id, "model": model}

    covered = {question_id for question_id, _, _ in pairs}
    missing = sorted(set(sample_by_id) - covered)
    return rows, key, missing


def blinding_key_file(
    key: dict[str, dict[str, str]], *, salt: str, seed: int
) -> dict[str, Any]:
    """Contenu du fichier de clé : correspondance, sel privé et graine."""
    return {"seed": seed, "salt": salt, "ratings": key}


def key_ratings(key: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Correspondance rating_id -> {question_id, model} d'un fichier de clé.

    Accepte le format actuel ({"seed", "salt", "ratings"}) et l'ancien format
    plat (rating_id -> {...}).
    """
    if isinstance(key.get("ratings"), dict):
        return key["ratings"]
    return key


def write_csv(
    rows: list[dict[str, Any]], path: str | Path, columns=TEMPLATE_COLUMNS
) -> Path:
    """Écrit une grille en CSV UTF-8 avec BOM (lisible directement dans Excel)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Lit une grille remplie ; accepte « , » ou « ; » (Excel en français)."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        text = handle.read()
    header = text.splitlines()[0] if text else ""
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return list(csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter))


# --------------------------------------------------------------------------
# 3. Validation
# --------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """Résultat de `validate_ratings` : erreurs et couverture par correcteur."""

    errors: list[dict[str, Any]] = field(default_factory=list)
    coverage: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "coverage": self.coverage}


def _parse_score(value: Any) -> int | None:
    """Convertit une note en entier 1-5, ou None si absente ou invalide."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        score = value
    else:
        text = str(value).strip()
        # Chiffres ASCII seulement : « ² » passe isdigit() mais fait planter int().
        if not re.fullmatch(r"-?[0-9]+", text):
            return None
        score = int(text)
    return score if SCORE_MIN <= score <= SCORE_MAX else None


def validate_ratings(
    rows: list[dict[str, Any]], expected_rating_ids: list[str] | None = None
) -> ValidationReport:
    """Vérifie les notes humaines.

    Erreurs signalées : colonnes manquantes, correcteur absent, rating_id vide,
    inconnu ou en double pour un même correcteur, note manquante, non entière
    ou hors de [1, 5]. La couverture indique, pour chaque correcteur, le nombre
    de lignes valides et les rating_id attendus non notés.
    """
    report = ValidationReport()
    expected = set(expected_rating_ids) if expected_rating_ids is not None else None

    if not rows:
        report.errors.append(
            {
                "row": None,
                "rating_id": None,
                "scorer": None,
                "field": None,
                "message": "grille vide : aucune ligne de note (fichier vide ou en-tête seul)",
            }
        )
        return report

    required = {"rating_id", "scorer", *CRITERIA}
    present = set(rows[0].keys()) if rows else set()
    missing_columns = sorted(required - present) if rows else []
    if missing_columns:
        report.errors.append(
            {
                "row": None,
                "rating_id": None,
                "scorer": None,
                "field": ",".join(missing_columns),
                "message": "colonnes manquantes",
            }
        )
        return report

    valid_by_scorer: dict[str, set[str]] = defaultdict(set)
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=2):  # ligne 1 = en-tête du CSV
        rating_id = str(row.get("rating_id") or "").strip()
        scorer = str(row.get("scorer") or "").strip()

        context = {
            "row": index,
            "rating_id": rating_id or None,
            "scorer": scorer or None,
        }

        def error(field_name: str, message: str, context=context) -> None:
            report.errors.append({**context, "field": field_name, "message": message})

        row_ok = True
        if not rating_id:
            error("rating_id", "rating_id vide")
            row_ok = False
        elif expected is not None and rating_id not in expected:
            error("rating_id", "rating_id inconnu")
            row_ok = False
        if not scorer:
            error("scorer", "identité du correcteur manquante")
            row_ok = False
        if rating_id and scorer:
            if (scorer, rating_id) in seen:
                error("rating_id", "note en double pour ce correcteur")
                row_ok = False
            seen.add((scorer, rating_id))
        for criterion in CRITERIA:
            raw = row.get(criterion)
            if raw is None or str(raw).strip() == "":
                error(criterion, "note manquante")
                row_ok = False
            elif _parse_score(raw) is None:
                error(
                    criterion,
                    f"note invalide {raw!r} : entier de {SCORE_MIN} à {SCORE_MAX}",
                )
                row_ok = False
        if row_ok:
            valid_by_scorer[scorer].add(rating_id)

    scorers = sorted({str(r.get("scorer") or "").strip() for r in rows} - {""})
    for scorer in scorers:
        rated = valid_by_scorer.get(scorer, set())
        entry: dict[str, Any] = {"valid_ratings": len(rated)}
        if expected is not None:
            entry["expected"] = len(expected)
            entry["coverage"] = (
                round(len(rated) / len(expected), 4) if expected else None
            )
            entry["missing_rating_ids"] = sorted(expected - rated)
        report.coverage[scorer] = entry
    return report


# --------------------------------------------------------------------------
# 4. Levée de l'aveugle
# --------------------------------------------------------------------------


def unblind_ratings(
    rows: list[dict[str, Any]],
    key: dict[str, dict[str, str]],
    *,
    allow_partial: bool = False,
) -> list[dict[str, Any]]:
    """Rattache chaque note valide à (question_id, model) et calcule overall_score.

    `key` est le fichier de clé (format actuel ou ancien, voir `key_ratings`).
    Lève ValueError si la validation échoue. Par défaut, chaque correcteur doit
    aussi avoir noté TOUTES les réponses de la grille : une couverture
    partielle ferait varier le nombre de correcteurs d'une réponse à l'autre
    et biaiserait l'accord humain/juge. ``allow_partial=True`` lève cette
    exigence explicitement (les réponses non notées sont alors absentes).
    """
    key = key_ratings(key)
    report = validate_ratings(rows, expected_rating_ids=list(key))
    if not report.ok:
        raise ValueError(
            f"notes invalides ({len(report.errors)} erreur(s)) : {report.errors[:3]}"
        )
    if not allow_partial:
        partial = {
            scorer: entry["missing_rating_ids"]
            for scorer, entry in report.coverage.items()
            if entry.get("missing_rating_ids")
        }
        if partial:
            details = "; ".join(
                f"{scorer} : {len(missing)} manquante(s) ({', '.join(missing[:5])}"
                f"{'…' if len(missing) > 5 else ''})"
                for scorer, missing in sorted(partial.items())
            )
            raise ValueError(
                f"couverture partielle, notation incomplète : {details}. "
                "Terminez la grille ou utilisez allow_partial (--allow-partial)."
            )

    records = []
    for row in rows:
        rating_id = str(row["rating_id"]).strip()
        scores = {criterion: _parse_score(row[criterion]) for criterion in CRITERIA}
        record = {
            "question_id": key[rating_id]["question_id"],
            "model": key[rating_id]["model"],
            **scores,
            "overall_score": round(sum(scores.values()) / len(CRITERIA), 2),
            "scorer": str(row["scorer"]).strip(),
            "notes": (row.get("notes") or "").strip() or None,
            "rating_id": rating_id,
        }
        records.append(record)
    records.sort(key=lambda r: (r["question_id"], r["model"], r["scorer"]))
    return records


def load_human_ratings(path: str | Path) -> list[dict[str, Any]]:
    """Charge un fichier de notes humaines levées de l'aveugle (JSON)."""
    data = _load_json(path)
    if not isinstance(data, list):
        raise TypeError("le fichier de notes humaines doit contenir une liste JSON")
    return data


__all__ = [
    "CRITERIA",
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SEED",
    "RATING_FIELDS",
    "TEMPLATE_COLUMNS",
    "ValidationReport",
    "blinding_key_file",
    "build_rating_template",
    "key_ratings",
    "load_human_ratings",
    "new_salt",
    "read_csv",
    "sample_manifest",
    "select_sample",
    "unblind_ratings",
    "validate_ratings",
    "write_csv",
]
