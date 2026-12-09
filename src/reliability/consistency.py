"""Cohérence du juge : réévaluer les mêmes réponses K fois et mesurer la stabilité.

1. `run_repeated_evaluations` appelle l'évaluateur existant (evaluate_file) K
   fois avec la même configuration (température, max_tokens, version du juge)
   et enregistre chaque exécution dans un fichier distinct, avec un `run_id`
   et l'indice de répétition. Les appels sont coûteux en tokens : utiliser un
   petit sous-ensemble (`question_ids` ou `limit`).
2. `compute_consistency` relit ces fichiers (analyse reproductible, sans API) :
   - par réponse (question_id, model) : moyenne, écart-type, étendue et accord
     exact (toutes les répétitions identiques) pour chaque critère et
     overall_score ;
   - agrégats par modèle et par critère ;
   - ICC(1,1) (corrélation intra-classe, modèle à un facteur aléatoire) sur
     overall_score, calculée avec numpy sur les réponses ayant au moins K
     répétitions réussies ;
   - liste des réponses instables.
"""

import json
import statistics
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.judge.evaluator import SCORE_KEYS, JudgeClient, JudgeConfig, evaluate_file

TARGETS = (*SCORE_KEYS, "overall_score")
DEFAULT_RUNS_DIR = Path("results/consistency")
DEFAULT_REPORT_PATH = Path("results/reports/consistency.json")
# Une réponse est instable si un critère varie d'au moins 2 points entre
# répétitions, ou si overall_score varie d'au moins 0.4 (deux points au total).
UNSTABLE_CRITERION_RANGE = 2
UNSTABLE_OVERALL_RANGE = 0.4


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(data: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    return path


# --------------------------------------------------------------------------
# 1. Évaluations répétées
# --------------------------------------------------------------------------


def run_repeated_evaluations(
    responses_path: str | Path,
    questions: Any,
    client: JudgeClient,
    *,
    k: int = 3,
    config: JudgeConfig | None = None,
    output_dir: str | Path = DEFAULT_RUNS_DIR,
    question_ids: list[str] | None = None,
    limit: int | None = None,
    run_id: str | None = None,
) -> list[Path]:
    """Évalue K fois les mêmes réponses et sauvegarde chaque répétition.

    Fichiers écrits : `<output_dir>/<run_id>_rep<i>.json` (i = 1..K), chaque
    enregistrement portant `run_id`, `repeat` et `k`, plus
    `<output_dir>/<run_id>_meta.json` (paramètres et sous-ensemble utilisés).
    Retourne la liste des fichiers de répétitions.
    """
    if k < 2:
        raise ValueError("k doit valoir au moins 2 pour mesurer une cohérence")
    config = config or JudgeConfig()
    output_dir = Path(output_dir)
    run_id = (
        run_id
        or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    )

    responses = _load_json(responses_path)
    if not isinstance(responses, list):
        raise TypeError("le fichier de réponses doit contenir une liste JSON")
    if question_ids is not None:
        wanted = {str(q) for q in question_ids}
        responses = [r for r in responses if str(r.get("question_id")) in wanted]
    if limit is not None:
        responses = responses[:limit]

    subset_path = _write_json(responses, output_dir / f"{run_id}_responses.json")
    _write_json(
        {
            "run_id": run_id,
            "k": k,
            "judge_params": config.as_dict(),
            "responses_source": str(responses_path),
            "responses_used": len(responses),
            "question_ids": sorted({str(r.get("question_id")) for r in responses}),
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        output_dir / f"{run_id}_meta.json",
    )

    paths = []
    for repeat in range(1, k + 1):
        path = output_dir / f"{run_id}_rep{repeat}.json"
        records = evaluate_file(
            subset_path, questions, client, config=config, output_path=path
        )
        for record in records:
            record.update({"run_id": run_id, "repeat": repeat, "k": k})
        paths.append(_write_json(records, path))
    return paths


def load_runs(source: str | Path | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Charge les répétitions (fichiers `*_rep*.json` d'un dossier, un fichier ou une liste)."""
    if isinstance(source, list):
        return source
    path = Path(source)
    if not path.exists():
        return []
    files = sorted(path.glob("*_rep*.json")) if path.is_dir() else [path]
    records: list[dict[str, Any]] = []
    for file in files:
        data = _load_json(file)
        if isinstance(data, list):
            records.extend(r for r in data if isinstance(r, dict) and "repeat" in r)
    return records


# --------------------------------------------------------------------------
# 2. Analyse
# --------------------------------------------------------------------------


def icc_oneway(matrix: list[list[float]]) -> float | None:
    """ICC(1,1) d'une matrice n éléments x k répétitions (plan équilibré).

    ICC = (MSB - MSW) / (MSB + (k - 1) * MSW). Retourne None si n < 2, k < 2
    ou si la variance totale est nulle (indéfini).
    """
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
        return None
    n, k = data.shape
    item_means = data.mean(axis=1)
    grand_mean = data.mean()
    msb = k * np.sum((item_means - grand_mean) ** 2) / (n - 1)
    msw = np.sum((data - item_means[:, None]) ** 2) / (n * (k - 1))
    denominator = msb + (k - 1) * msw
    if denominator == 0:
        return None
    return round(float((msb - msw) / denominator), 4)


def _item_stats(values: list[float]) -> dict[str, Any]:
    return {
        "mean": round(statistics.fmean(values), 4),
        "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
        "range": round(max(values) - min(values), 4),
        "exact_match": len(set(values)) == 1,
    }


def compute_consistency(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Construit le rapport de cohérence à partir des répétitions enregistrées."""
    successful = [
        r
        for r in records
        if r.get("status") == "success"
        and all(isinstance(r.get(t), (int, float)) for t in TARGETS)
    ]
    by_item: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in successful:
        by_item[(str(record.get("question_id")), str(record.get("model")))].append(
            record
        )

    items = []
    for (question_id, model), runs in sorted(by_item.items()):
        if len(runs) < 2:
            continue
        runs = sorted(runs, key=lambda r: (str(r.get("run_id")), r.get("repeat", 0)))
        stats = {t: _item_stats([float(r[t]) for r in runs]) for t in TARGETS}
        unstable_reasons = [
            t for t in SCORE_KEYS if stats[t]["range"] >= UNSTABLE_CRITERION_RANGE
        ]
        if stats["overall_score"]["range"] >= UNSTABLE_OVERALL_RANGE:
            unstable_reasons.append("overall_score")
        items.append(
            {
                "question_id": question_id,
                "model": model,
                "repeats": len(runs),
                "overall_scores": [float(r["overall_score"]) for r in runs],
                "stats": stats,
                "unstable": bool(unstable_reasons),
                "unstable_on": unstable_reasons,
            }
        )

    def aggregate(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {"items": 0}
        result: dict[str, Any] = {"items": len(group)}
        for target in TARGETS:
            result[target] = {
                "mean_std": round(
                    statistics.fmean(i["stats"][target]["std"] for i in group), 4
                ),
                "exact_match_rate": round(
                    sum(i["stats"][target]["exact_match"] for i in group) / len(group),
                    4,
                ),
            }
        result["unstable_items"] = sum(1 for i in group if i["unstable"])
        return result

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_model[item["model"]].append(item)

    # ICC sur un plan équilibré : on garde les K premières répétitions des
    # réponses qui en ont au moins K (K = nombre minimal commun).
    icc = None
    icc_items = 0
    common_k = min((i["repeats"] for i in items), default=0)
    if common_k >= 2:
        matrix = [i["overall_scores"][:common_k] for i in items]
        icc = icc_oneway(matrix)
        icc_items = len(matrix)

    unstable = [
        {
            "question_id": i["question_id"],
            "model": i["model"],
            "overall_scores": i["overall_scores"],
            "unstable_on": i["unstable_on"],
        }
        for i in items
        if i["unstable"]
    ]

    run_ids = sorted({str(r.get("run_id")) for r in records if r.get("run_id")})
    params = sorted(
        {
            json.dumps(r.get("judge_params"), sort_keys=True)
            for r in records
            if r.get("judge_params")
        }
    )
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "method": {
            "icc": "ICC(1,1), one-way random effects, on overall_score",
            "unstable": f"any criterion range >= {UNSTABLE_CRITERION_RANGE} or overall_score "
            f"range >= {UNSTABLE_OVERALL_RANGE}",
            "std": "sample standard deviation across repeats",
        },
        "summary": {
            "records": len(records),
            "successful_records": len(successful),
            "failed_excluded": len(records) - len(successful),
            "items_with_repeats": len(items),
            "run_ids": run_ids,
            "judge_params": [json.loads(p) for p in params],
            "fixed_params": len(params) <= 1,
        },
        "global": aggregate(items),
        "per_model": {
            model: aggregate(group) for model, group in sorted(by_model.items())
        },
        "icc_overall_score": {"value": icc, "items": icc_items, "k": common_k or None},
        "unstable_items": unstable,
        "items": items,
    }


def save_report(report: dict[str, Any], path: str | Path = DEFAULT_REPORT_PATH) -> Path:
    return _write_json(report, Path(path))


def run(
    runs: str | Path = DEFAULT_RUNS_DIR, output_path: str | Path = DEFAULT_REPORT_PATH
) -> dict[str, Any]:
    """Relit les répétitions, calcule la cohérence et sauvegarde le rapport."""
    report = compute_consistency(load_runs(runs))
    report["inputs"] = {"runs": str(runs)}
    save_report(report, output_path)
    return report


__all__ = [
    "compute_consistency",
    "icc_oneway",
    "load_runs",
    "run",
    "run_repeated_evaluations",
    "save_report",
]


if __name__ == "__main__":
    # python -m src.reliability.consistency (chemins par défaut, aucun appel API)
    print(json.dumps(run()["global"], ensure_ascii=False, indent=2))
