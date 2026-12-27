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

Une analyse porte sur UN seul run_id : mélanger deux campagnes de répétitions
fusionnerait leurs répétitions (6 au lieu de 3) et fausserait l'ICC. Par
défaut, la campagne la plus récente est analysée ; les autres sont listées.
Un run normal du juge (une évaluation par réponse, sans champ `repeat`) ne
permet pas de mesurer la cohérence : l'analyse le signale explicitement.

Emplacement : <run-dir>/consistency/ pour les répétitions et
<run-dir>/reports/consistency.json pour le rapport (voir run_dir.py).
"""

import argparse
import json
import statistics
import sys
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.judge.evaluator import SCORE_KEYS, JudgeClient, JudgeConfig, evaluate_file
from src.reliability.run_dir import RunDirError, reports_dir, resolve_run_dir

TARGETS = (*SCORE_KEYS, "overall_score")
CONSISTENCY_DIRNAME = "consistency"
REPORT_NAME = "consistency.json"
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
    output_dir: str | Path,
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
        raise FileNotFoundError(f"répétitions introuvables : {path}")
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


class ConsistencyInputError(ValueError):
    """Les répétitions ne permettent pas une analyse correcte (runs mélangés, doublons)."""


def run_ids_of(records: list[dict[str, Any]]) -> list[str]:
    """run_id distincts présents, triés (les run_id générés commencent par l'horodatage)."""
    return sorted(
        {str(r.get("run_id")) for r in records if r.get("run_id") is not None}
    )


def _validate_single_run(records: list[dict[str, Any]]) -> None:
    run_ids = run_ids_of(records)
    if len(run_ids) > 1:
        raise ConsistencyInputError(
            f"plusieurs run_id mélangés ({', '.join(run_ids)}) : analysez un seul run "
            "(paramètre run_id), sinon les répétitions sont fusionnées et l'ICC est faux"
        )
    if any(r.get("run_id") is None for r in records):
        raise ConsistencyInputError(
            "enregistrement sans run_id : impossible de grouper par run"
        )
    seen: set[tuple[str, str, Any]] = set()
    for r in records:
        key = (str(r.get("question_id")), str(r.get("model")), r.get("repeat"))
        if key in seen:
            raise ConsistencyInputError(
                f"répétition en double : question {key[0]}, modèle {key[1]}, repeat {key[2]}"
            )
        seen.add(key)


def compute_consistency(
    records: list[dict[str, Any]], run_id: str | None = None
) -> dict[str, Any]:
    """Construit le rapport de cohérence d'UN run à partir de ses répétitions.

    Si ``run_id`` est donné, seuls ses enregistrements sont gardés. Lève
    ConsistencyInputError si plusieurs run_id restent mélangés ou si un couple
    (réponse, repeat) apparaît deux fois.
    """
    if run_id is not None:
        records = [r for r in records if str(r.get("run_id")) == str(run_id)]
    _validate_single_run(records)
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

    run_ids = run_ids_of(records)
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


def save_report(report: dict[str, Any], path: str | Path) -> Path:
    return _write_json(report, Path(path))


def run(
    run_dir: str | Path | None = None,
    *,
    runs: str | Path | list[dict[str, Any]] | None = None,
    run_id: str | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Analyse les répétitions d'un run et écrit <run-dir>/reports/consistency.json.

    ``run_dir`` vaut par défaut le run le plus récent de results/judge_runs/ ;
    les répétitions sont lues dans <run-dir>/consistency/. Sans ``run_id``, la
    campagne la plus récente est analysée et les autres sont listées dans
    ``summary.ignored_run_ids``. Lève RunDirError s'il n'y a aucune répétition.
    """
    if runs is None or output_path is None:
        run_path = resolve_run_dir(run_dir)
        if runs is None:
            runs = run_path / CONSISTENCY_DIRNAME
            if not runs.is_dir() or not any(runs.glob("*_rep*.json")):
                raise RunDirError(
                    f"aucune répétition dans {runs} : un run normal du juge contient une "
                    "seule évaluation par réponse, la cohérence ne peut pas en être tirée. "
                    "Lancez d'abord scripts/run_consistency.py"
                )
        if output_path is None:
            output_path = reports_dir(run_path) / REPORT_NAME
    records = load_runs(runs)
    if not records:
        raise RunDirError(
            f"aucun enregistrement avec un champ 'repeat' dans {runs} : "
            "ce ne sont pas des évaluations répétées"
        )
    available = run_ids_of(records)
    selected = run_id if run_id is not None else (available[-1] if available else None)
    report = compute_consistency(records, selected)
    report["summary"]["ignored_run_ids"] = [r for r in available if r != selected]
    report["inputs"] = {"runs": str(runs) if not isinstance(runs, list) else "<list>"}
    save_report(report, output_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cohérence du juge (évaluations répétées)."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="dossier du run (défaut : le plus récent de results/judge_runs/)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="campagne de répétitions à analyser (défaut : la plus récente)",
    )
    args = parser.parse_args(argv)
    try:
        report = run(args.run_dir, run_id=args.run_id)
    except (RunDirError, FileNotFoundError, ConsistencyInputError) as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    ignored = report["summary"]["ignored_run_ids"]
    if ignored:
        print(
            f"avertissement : campagnes ignorées : {', '.join(ignored)}",
            file=sys.stderr,
        )
    print(json.dumps(report["global"], ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "CONSISTENCY_DIRNAME",
    "ConsistencyInputError",
    "compute_consistency",
    "icc_oneway",
    "load_runs",
    "main",
    "run",
    "run_ids_of",
    "run_repeated_evaluations",
    "save_report",
]


if __name__ == "__main__":
    # python -m src.reliability.consistency [--run-dir ...] [--run-id ...]
    sys.exit(main())
