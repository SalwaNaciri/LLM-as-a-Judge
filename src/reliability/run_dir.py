"""Résolution du dossier d'un run du juge (results/judge_runs/<run-id>/).

Un run réel produit par ``scripts/run_judge_real.py`` a cette structure :

    results/judge_runs/<run-id>/
        manifest.json
        responses/     réponses des modèles jugées
        evaluations/   notes du juge (score)
        pairwise/      comparaisons par paires
        rankings/      classement
        reports/       rapports de fiabilité (écrits par src/reliability)

Toutes les analyses de fiabilité et le dashboard lisent un seul run, choisi
avec ``--run-dir``. Par défaut, c'est le run le plus récent (``generated_at``
du manifeste, sinon date de modification du dossier). Un dossier d'entrée
manquant lève ``RunDirError`` avec un message clair, au lieu de produire un
rapport vide.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

RUNS_ROOT = Path("results/judge_runs")
REPORTS_DIRNAME = "reports"
INPUT_DIRNAMES = ("responses", "evaluations", "pairwise", "rankings")


class RunDirError(FileNotFoundError):
    """Le dossier du run ou un de ses dossiers d'entrée est introuvable."""


def _run_timestamp(run_dir: Path) -> float:
    manifest = run_dir / "manifest.json"
    try:
        generated_at = json.loads(manifest.read_text(encoding="utf-8"))["generated_at"]
        return datetime.fromisoformat(str(generated_at)).timestamp()
    except (OSError, ValueError, KeyError, TypeError):
        return run_dir.stat().st_mtime


def list_runs(root: str | Path = RUNS_ROOT) -> list[Path]:
    """Liste les dossiers de runs, du plus ancien au plus récent."""
    base = Path(root)
    if not base.is_dir():
        return []
    runs = [
        path
        for path in base.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    ]
    return sorted(runs, key=lambda path: (_run_timestamp(path), path.name))


def latest_run_dir(root: str | Path = RUNS_ROOT) -> Path:
    """Retourne le run le plus récent, ou lève RunDirError s'il n'y en a aucun."""
    runs = list_runs(root)
    if not runs:
        raise RunDirError(
            f"aucun run trouvé dans {Path(root)} : lancez scripts/run_judge_real.py "
            "ou passez --run-dir"
        )
    return runs[-1]


def resolve_run_dir(
    run_dir: str | Path | None = None, root: str | Path = RUNS_ROOT
) -> Path:
    """Retourne ``run_dir`` s'il existe, sinon le run le plus récent de ``root``."""
    if run_dir is None:
        return latest_run_dir(root)
    path = Path(run_dir)
    if not path.is_dir():
        raise RunDirError(f"dossier de run introuvable : {path}")
    return path


def input_dir(run_dir: str | Path, name: str) -> Path:
    """Retourne ``<run_dir>/<name>`` ; lève RunDirError s'il manque ou ne contient aucun JSON."""
    path = Path(run_dir) / name
    if not path.is_dir():
        raise RunDirError(
            f"dossier d'entrée manquant : {path} (le run {Path(run_dir).name} "
            f"n'a pas d'étape {name})"
        )
    if not any(path.glob("*.json")):
        raise RunDirError(f"dossier d'entrée vide : {path} (aucun fichier .json)")
    return path


def optional_input_dir(run_dir: str | Path, name: str) -> Path | None:
    """Comme ``input_dir`` mais retourne None si le dossier est absent ou vide."""
    try:
        return input_dir(run_dir, name)
    except RunDirError:
        return None


def reports_dir(run_dir: str | Path) -> Path:
    """Dossier des rapports de fiabilité du run (créé à l'écriture)."""
    return Path(run_dir) / REPORTS_DIRNAME


__all__ = [
    "INPUT_DIRNAMES",
    "REPORTS_DIRNAME",
    "RUNS_ROOT",
    "RunDirError",
    "input_dir",
    "latest_run_dir",
    "list_runs",
    "optional_input_dir",
    "reports_dir",
    "resolve_run_dir",
]
