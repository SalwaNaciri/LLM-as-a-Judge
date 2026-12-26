"""Chargement des fichiers d'un run du juge pour le dashboard.

Le dashboard ne fait aucun appel API : il lit uniquement les fichiers locaux
d'UN run, ``results/judge_runs/<run-id>/`` (voir src/reliability/run_dir.py).

- Dossiers obligatoires : responses/ et evaluations/. S'ils manquent (ou si
  le run lui-même manque), ``load_bundle`` lève RunDirError avec un message
  clair, au lieu de renvoyer des DataFrames vides.
- Dossiers optionnels : pairwise/, rankings/ et reports/. Leur absence est
  normale (étape non lancée) : ils sont listés dans ``missing_optional``.

Les chargeurs bas niveau tolèrent les fichiers vides ou mal formés (ignorés et
listés dans `warnings`). `load_bundle` regroupe tout en un seul objet, que
l'application met en cache une seule fois et partage entre les pages.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.reliability.run_dir import RUNS_ROOT, RunDirError, resolve_run_dir

DEFAULT_QUESTIONS_PATH = Path("data/benchmark/benchmark.json")

# Sous-dossiers d'un run et motif des fichiers lus.
SOURCES = {
    "responses": ("responses", "*.json"),
    "evaluations": ("evaluations", "*.json"),
    "pairwise": ("pairwise", "*.json"),
    "rankings": ("rankings", "*.json"),
}
REPORTS = ("human_agreement", "position_bias", "verbosity_bias", "consistency")
REQUIRED_DIRS = ("responses", "evaluations")
OPTIONAL_DIRS = ("pairwise", "rankings", "reports")

# Les fichiers d'exemple synthétiques (ex. sample_responses.json) ne sont pas
# des résultats réels : ils sont exclus par défaut.
SAMPLE_PREFIX = "sample_"


@dataclass
class ResultsBundle:
    """Toutes les données affichées par le dashboard."""

    root: str
    questions: pd.DataFrame
    responses: pd.DataFrame
    evaluations: pd.DataFrame
    pairwise: pd.DataFrame
    ranking: pd.DataFrame
    head_to_head: pd.DataFrame
    reports: dict[str, dict[str, Any]]
    files: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return self.responses.empty and self.evaluations.empty and self.pairwise.empty


def _read_json(path: Path, warnings: list[str]) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append(f"{path.as_posix()} ignoré : {exc}")
        return None


def list_files(
    folder: Path, pattern: str = "*.json", include_samples: bool = False
) -> list[Path]:
    """Fichiers d'un dossier triés par nom ; [] si le dossier n'existe pas."""
    if not folder.is_dir():
        return []
    return sorted(
        path
        for path in folder.glob(pattern)
        if path.is_file()
        and (include_samples or not path.name.startswith(SAMPLE_PREFIX))
    )


def load_records(
    folder: str | Path,
    pattern: str = "*.json",
    *,
    include_samples: bool = False,
    warnings: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Concatène les fichiers JSON (listes d'objets) d'un dossier en un DataFrame.

    Ajoute une colonne `source_file`. Retourne (DataFrame, fichiers lus).
    """
    warnings = warnings if warnings is not None else []
    frames, used = [], []
    for path in list_files(Path(folder), pattern, include_samples):
        data = _read_json(path, warnings)
        if data is None:
            continue
        if not isinstance(data, list):
            warnings.append(f"{path.as_posix()} ignoré : une liste JSON est attendue")
            continue
        rows = [row for row in data if isinstance(row, dict)]
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        frame["source_file"] = path.name
        frames.append(frame)
        used.append(path.as_posix())
    if not frames:
        return pd.DataFrame(), used
    return pd.concat(frames, ignore_index=True), used


def load_rankings(
    folder: str | Path, *, warnings: list[str] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Charge le classement persistant (fichier le plus récent par nom).

    Accepte `{"ranking": [...], "head_to_head": [...]}` (save_ranking) ou une
    simple liste de lignes de classement.
    """
    warnings = warnings if warnings is not None else []
    files = list_files(Path(folder), "*.json", include_samples=False)
    for path in reversed(files):
        data = _read_json(path, warnings)
        if isinstance(data, dict) and isinstance(data.get("ranking"), list):
            ranking = pd.DataFrame(data["ranking"])
            h2h = pd.DataFrame(data.get("head_to_head") or [])
            return ranking, h2h, [path.as_posix()]
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return pd.DataFrame(data), pd.DataFrame(), [path.as_posix()]
    return pd.DataFrame(), pd.DataFrame(), []


def load_reports(
    folder: str | Path, *, warnings: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Charge les rapports de fiabilité connus présents dans <run-dir>/reports/."""
    warnings = warnings if warnings is not None else []
    reports = {}
    for name in REPORTS:
        path = Path(folder) / f"{name}.json"
        if path.is_file():
            data = _read_json(path, warnings)
            if isinstance(data, dict):
                reports[name] = data
    return reports


def load_questions(
    path: str | Path, *, warnings: list[str] | None = None
) -> pd.DataFrame:
    """Charge le benchmark (format {"metadata", "questions"} ou liste)."""
    warnings = warnings if warnings is not None else []
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    data = _read_json(path, warnings)
    if isinstance(data, dict):
        data = data.get("questions")
    if not isinstance(data, list):
        return pd.DataFrame()
    frame = pd.DataFrame([q for q in data if isinstance(q, dict)])
    if "question_id" not in frame and "id" in frame:
        frame["question_id"] = frame["id"]
    if "question_id" in frame:
        frame["question_id"] = frame["question_id"].astype(str)
    return frame


def _with_question_meta(frame: pd.DataFrame, questions: pd.DataFrame) -> pd.DataFrame:
    """Ajoute category / question_type / language depuis le benchmark si absents."""
    if frame.empty or "question_id" not in frame:
        return frame
    frame = frame.copy()
    frame["question_id"] = frame["question_id"].astype(str)
    if questions.empty or "question_id" not in questions:
        return frame
    meta_cols = [c for c in ("category", "question_type", "language") if c in questions]
    meta = questions[["question_id", *meta_cols]].drop_duplicates("question_id")
    merged = frame.merge(meta, on="question_id", how="left", suffixes=("", "_q"))
    for col in meta_cols:
        if f"{col}_q" in merged:
            if col in frame:
                merged[col] = merged[col].fillna(merged[f"{col}_q"])
            else:
                merged[col] = merged[f"{col}_q"]
            merged = merged.drop(columns=f"{col}_q")
    return merged


def _check_required(root: Path, include_samples: bool) -> None:
    for name in REQUIRED_DIRS:
        folder = root / name
        if not folder.is_dir():
            raise RunDirError(
                f"dossier obligatoire manquant : {folder.as_posix()} "
                f"(le run {root.name} n'a pas d'étape {name})"
            )
        if not list_files(folder, "*.json", include_samples):
            raise RunDirError(
                f"dossier obligatoire vide : {folder.as_posix()} (aucun fichier .json)"
            )


def load_bundle(
    run_dir: str | Path | None = None,
    questions_path: str | Path = DEFAULT_QUESTIONS_PATH,
    *,
    include_samples: bool = False,
    runs_root: str | Path = RUNS_ROOT,
) -> ResultsBundle:
    """Charge un run (par défaut le plus récent de ``runs_root``).

    Lève RunDirError si le run, responses/ ou evaluations/ manque. Les dossiers
    optionnels absents sont listés dans ``missing_optional``.
    """
    root = resolve_run_dir(run_dir, runs_root)
    _check_required(root, include_samples)
    warnings: list[str] = []
    files: dict[str, list[str]] = {}
    missing_optional = [name for name in OPTIONAL_DIRS if not (root / name).is_dir()]

    questions = load_questions(questions_path, warnings=warnings)
    frames = {}
    for name in ("responses", "evaluations", "pairwise"):
        subdir, pattern = SOURCES[name]
        frame, used = load_records(
            root / subdir, pattern, include_samples=include_samples, warnings=warnings
        )
        frames[name] = _with_question_meta(frame, questions)
        files[name] = used

    ranking, h2h, ranking_files = load_rankings(root / "rankings", warnings=warnings)
    files["rankings"] = ranking_files
    reports = load_reports(root / "reports", warnings=warnings)
    files["reports"] = sorted(reports)

    return ResultsBundle(
        root=root.as_posix(),
        questions=questions,
        responses=frames["responses"],
        evaluations=frames["evaluations"],
        pairwise=frames["pairwise"],
        ranking=ranking,
        head_to_head=h2h,
        reports=reports,
        files=files,
        warnings=warnings,
        missing_optional=missing_optional,
    )


def filter_options(bundle: ResultsBundle) -> dict[str, list[str]]:
    """Valeurs disponibles pour les filtres partagés (catégorie, type, modèle)."""

    def values(column: str, *frames: pd.DataFrame) -> list[str]:
        found: set[str] = set()
        for frame in frames:
            if column in frame:
                found.update(str(v) for v in frame[column].dropna().unique())
        return sorted(found)

    models = values("model", bundle.responses, bundle.evaluations)
    if "pair" in bundle.pairwise:
        for pair in bundle.pairwise["pair"].dropna():
            models = sorted(set(models) | {str(m) for m in pair})
    return {
        "category": values(
            "category", bundle.questions, bundle.responses, bundle.evaluations
        ),
        "question_type": values(
            "question_type", bundle.questions, bundle.responses, bundle.evaluations
        ),
        "model": models,
    }


def apply_filters(
    frame: pd.DataFrame,
    *,
    categories: list[str] | None = None,
    question_types: list[str] | None = None,
    models: list[str] | None = None,
) -> pd.DataFrame:
    """Filtre un DataFrame ; un filtre vide ou une colonne absente ne filtre rien.

    Pour les résultats pairwise (sans colonne `model`), une comparaison est
    gardée si ses deux modèles font partie de la sélection.
    """
    if frame.empty:
        return frame
    mask = pd.Series(True, index=frame.index)
    if categories and "category" in frame:
        mask &= frame["category"].astype(str).isin(categories)
    if question_types and "question_type" in frame:
        mask &= frame["question_type"].astype(str).isin(question_types)
    if models:
        if "model" in frame:
            mask &= frame["model"].astype(str).isin(models)
        elif "pair" in frame:
            selected = set(models)
            mask &= frame["pair"].apply(
                lambda pair: isinstance(pair, list) and set(map(str, pair)) <= selected
            )
    return frame[mask]


__all__ = [
    "DEFAULT_QUESTIONS_PATH",
    "OPTIONAL_DIRS",
    "REQUIRED_DIRS",
    "ResultsBundle",
    "RunDirError",
    "apply_filters",
    "filter_options",
    "list_files",
    "load_bundle",
    "load_questions",
    "load_rankings",
    "load_records",
    "load_reports",
]
