"""Accord entre les notes humaines et le juge LLM.

On joint les notes humaines (levées de l'aveugle, voir human_rating.py) et les
évaluations du juge sur (question_id, model), puis on compare chaque critère et
overall_score avec trois mesures :

- corrélation de Spearman (scipy) : le juge classe-t-il les réponses dans le
  même ordre que les humains ?
- kappa de Cohen pondéré quadratique (scikit-learn) : accord sur l'échelle 1-5,
  en pénalisant davantage les grands écarts ;
- MAE : écart moyen absolu, en points sur 5.

Quand plusieurs correcteurs ont noté la même réponse, la référence humaine est
la moyenne de leurs notes. Le kappa exige des catégories entières : les
moyennes (et overall_score) sont arrondies à l'entier le plus proche
(x.5 arrondi vers le haut) avant son calcul. Les cas dégénérés (moins de 2
paires, colonne constante) renvoient None avec un drapeau explicatif au lieu de
lever une exception.

overall_score est recalculé comme la moyenne des cinq critères (même règle que
le juge) pour les deux côtés, après moyenne des correcteurs. La valeur stockée
par le juge est comparée à ce recalcul : les écarts sont comptés dans
summary.judge_overall_mismatches (0 attendu).
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from src.judge.evaluator import SCORE_KEYS, SCORE_MAX, SCORE_MIN
from src.reliability.run_dir import RunDirError, input_dir, reports_dir, resolve_run_dir

TARGETS = (*SCORE_KEYS, "overall_score")
MIN_PAIRS = 2

OVERALL_TOLERANCE = 0.01

DEFAULT_HUMAN_PATH = Path("results/human_ratings/human_ratings.json")
REPORT_NAME = "human_agreement.json"


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_judge_evaluations(
    source: str | Path | list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Charge les évaluations du juge depuis une liste, un fichier ou un dossier.

    Pour un dossier, tous les fichiers `*.json` contenant une liste sont lus.
    """
    if isinstance(source, list):
        return source
    path = Path(source)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    records: list[dict[str, Any]] = []
    for file in files:
        data = _load_json(file)
        if isinstance(data, list):
            records.extend(item for item in data if isinstance(item, dict))
    return records


def _is_score(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _average_by_item(
    records: list[dict[str, Any]], *, require_success: bool
) -> dict[tuple[str, str], dict[str, Any]]:
    """Moyenne des notes par (question_id, model), avec le nombre de notes."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if require_success and record.get("status") != "success":
            continue
        if not all(_is_score(record.get(key)) for key in SCORE_KEYS):
            continue
        grouped[(str(record.get("question_id")), str(record.get("model")))].append(
            record
        )

    items = {}
    for key, group in grouped.items():
        item: dict[str, Any] = {"n_ratings": len(group)}
        for target in SCORE_KEYS:
            item[target] = sum(r[target] for r in group) / len(group)
        item["overall_score"] = sum(item[t] for t in SCORE_KEYS) / len(SCORE_KEYS)
        items[key] = item
    return items


def join_ratings(
    human_ratings: list[dict[str, Any]], judge_evaluations: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Joint humains et juge sur (question_id, model).

    Retourne les paires appariées et un résumé (effectifs, éléments non appariés).
    """
    human = _average_by_item(human_ratings, require_success=False)
    judge = _average_by_item(judge_evaluations, require_success=True)

    pairs = []
    for key in sorted(set(human) & set(judge)):
        question_id, model = key
        row: dict[str, Any] = {
            "question_id": question_id,
            "model": model,
            "n_human_ratings": human[key]["n_ratings"],
        }
        for target in TARGETS:
            row[f"human_{target}"] = human[key][target]
            row[f"judge_{target}"] = judge[key][target]
        pairs.append(row)

    summary = {
        "human_items": len(human),
        "judge_items": len(judge),
        "paired_items": len(pairs),
        "human_only": [list(k) for k in sorted(set(human) - set(judge))],
        "scorers": sorted(
            {str(r.get("scorer")) for r in human_ratings if r.get("scorer")}
        ),
    }
    return pairs, summary


def overall_mismatches(judge_evaluations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Évaluations dont l'overall_score stocké diffère de la moyenne des 5 critères."""
    mismatches = []
    for record in judge_evaluations:
        if record.get("status") != "success" or not _is_score(
            record.get("overall_score")
        ):
            continue
        if not all(_is_score(record.get(key)) for key in SCORE_KEYS):
            continue
        recomputed = sum(record[key] for key in SCORE_KEYS) / len(SCORE_KEYS)
        if abs(record["overall_score"] - recomputed) > OVERALL_TOLERANCE:
            mismatches.append(
                {
                    "question_id": record.get("question_id"),
                    "model": record.get("model"),
                    "stored": record["overall_score"],
                    "recomputed": round(recomputed, 4),
                }
            )
    return mismatches


def _round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def agreement_metrics(human: list[float], judge: list[float]) -> dict[str, Any]:
    """Spearman, kappa pondéré quadratique et MAE sur des paires de notes.

    Ne lève jamais d'exception pour des données dégénérées : les métriques non
    calculables valent None et `flags` explique pourquoi.
    """
    if len(human) != len(judge):
        raise ValueError("human et judge doivent avoir la même longueur")

    n = len(human)
    result: dict[str, Any] = {
        "n": n,
        "spearman": None,
        "spearman_p": None,
        "kappa_quadratic": None,
        "mae": None,
        "flags": [],
    }
    if n == 0:
        result["flags"].append("no_pairs")
        return result

    result["mae"] = round(
        sum(abs(h - j) for h, j in zip(human, judge, strict=True)) / n, 4
    )
    if n < MIN_PAIRS:
        result["flags"].append("insufficient_data")
        return result

    human_constant = len(set(human)) == 1
    judge_constant = len(set(judge)) == 1
    if human_constant:
        result["flags"].append("constant_human")
    if judge_constant:
        result["flags"].append("constant_judge")

    if not (human_constant or judge_constant):
        rho, p_value = spearmanr(human, judge)
        if math.isfinite(rho):
            result["spearman"] = round(float(rho), 4)
            result["spearman_p"] = (
                round(float(p_value), 6) if math.isfinite(p_value) else None
            )

    human_int = [_round_half_up(v) for v in human]
    judge_int = [_round_half_up(v) for v in judge]
    if human_int == judge_int:
        # Accord parfait : le kappa vaut 1 par définition, même si sklearn
        # renverrait NaN quand une seule catégorie est utilisée.
        result["kappa_quadratic"] = 1.0
    elif len(set(human_int)) > 1 or len(set(judge_int)) > 1:
        kappa = cohen_kappa_score(
            human_int,
            judge_int,
            weights="quadratic",
            labels=list(range(SCORE_MIN, SCORE_MAX + 1)),
        )
        if math.isfinite(kappa):
            result["kappa_quadratic"] = round(float(kappa), 4)
    return result


def _metrics_by_target(pairs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        target: agreement_metrics(
            [p[f"human_{target}"] for p in pairs], [p[f"judge_{target}"] for p in pairs]
        )
        for target in TARGETS
    }


def compute_agreement(
    human_ratings: list[dict[str, Any]], judge_evaluations: list[dict[str, Any]]
) -> dict[str, Any]:
    """Construit le rapport complet : global, par modèle, et paires utilisées."""
    pairs, summary = join_ratings(human_ratings, judge_evaluations)
    summary["judge_overall_mismatches"] = overall_mismatches(judge_evaluations)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_model[pair["model"]].append(pair)

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "method": {
            "join": "inner join on (question_id, model); human reference = mean of raters",
            "judge_filter": "status == 'success' with five numeric scores",
            "kappa": "Cohen kappa, quadratic weights, labels 1-5, scores rounded half up",
            "min_pairs": MIN_PAIRS,
            "overall_score": "mean of the five criteria, recomputed on both sides",
        },
        "summary": summary,
        "global": _metrics_by_target(pairs),
        "per_model": {
            model: _metrics_by_target(rows) for model, rows in sorted(by_model.items())
        },
        "pairs": pairs,
    }


def report_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Aplatis le rapport en lignes (scope, model, target, métriques) pour un CSV."""
    rows = []
    scopes = [("global", None, report["global"])] + [
        ("model", model, metrics) for model, metrics in report["per_model"].items()
    ]
    for scope, model, metrics in scopes:
        for target, values in metrics.items():
            rows.append(
                {
                    "scope": scope,
                    "model": model or "",
                    "target": target,
                    "n": values["n"],
                    "spearman": values["spearman"],
                    "spearman_p": values["spearman_p"],
                    "kappa_quadratic": values["kappa_quadratic"],
                    "mae": values["mae"],
                    "flags": ";".join(values["flags"]),
                }
            )
    return rows


def save_report(report: dict[str, Any], path: str | Path) -> tuple[Path, Path]:
    """Écrit le rapport JSON et un CSV résumé à côté (même nom, extension .csv)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    csv_path = path.with_suffix(".csv")
    rows = report_rows(report)
    with open(csv_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["scope"])
        writer.writeheader()
        writer.writerows(rows)
    return path, csv_path


def run(
    run_dir: str | Path | None = None,
    *,
    human_path: str | Path = DEFAULT_HUMAN_PATH,
    evaluations: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Calcule l'accord humain/juge d'un run et écrit <run-dir>/reports/human_agreement.json.

    ``run_dir`` vaut par défaut le run le plus récent de results/judge_runs/.
    Lève RunDirError si le run ou son dossier evaluations/ manque, et
    FileNotFoundError si le fichier des notes humaines est introuvable.
    """
    human_path = Path(human_path)
    if not human_path.is_file():
        raise FileNotFoundError(
            f"notes humaines introuvables : {human_path} "
            "(lancez d'abord scripts/human_rating.py unblind)"
        )
    if evaluations is None or output_path is None:
        run_path = resolve_run_dir(run_dir)
        if evaluations is None:
            evaluations = input_dir(run_path, "evaluations")
        if output_path is None:
            output_path = reports_dir(run_path) / REPORT_NAME
    human = _load_json(human_path)
    report = compute_agreement(human, load_judge_evaluations(evaluations))
    report["inputs"] = {
        "human_ratings": str(human_path),
        "evaluations": str(evaluations),
    }
    save_report(report, output_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Accord entre notes humaines et juge LLM."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="dossier du run (défaut : le plus récent de results/judge_runs/)",
    )
    parser.add_argument(
        "--human",
        type=Path,
        default=DEFAULT_HUMAN_PATH,
        help=f"notes humaines levées de l'aveugle (défaut : {DEFAULT_HUMAN_PATH})",
    )
    args = parser.parse_args(argv)
    try:
        report = run(args.run_dir, human_path=args.human)
    except (RunDirError, FileNotFoundError) as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    mismatches = report["summary"]["judge_overall_mismatches"]
    if mismatches:
        print(
            f"avertissement : {len(mismatches)} overall_score du juge différent(s) "
            "de la moyenne des critères",
            file=sys.stderr,
        )
    print(json.dumps(report["global"], ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "TARGETS",
    "agreement_metrics",
    "compute_agreement",
    "join_ratings",
    "load_judge_evaluations",
    "main",
    "overall_mismatches",
    "report_rows",
    "run",
    "save_report",
]


if __name__ == "__main__":
    # python -m src.reliability.human_agreement [--run-dir ...] [--human ...]
    sys.exit(main())
