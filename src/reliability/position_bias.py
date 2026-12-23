"""Mesure du biais de position du juge pairwise.

Le juge pairwise voit deux réponses, affichées en position A et B, et chaque
paire est jugée dans les deux ordres (enregistrements `reversed=False` et
`reversed=True`, voir src/judge/pairwise.py). Sans biais :

- le verdict ne dépend pas de l'ordre : le taux d'inversion (flip rate), part
  des paires dont les deux ordres désignent des gagnants différents, est faible ;
- parmi les verdicts non nuls, la réponse affichée en A gagne environ 50 % du temps.

Les comparaisons en échec (status != "success") sont exclues et comptées.
Chaque taux est accompagné de son effectif et d'un intervalle de confiance de
Wilson à 95 % ; le taux de victoire de A est aussi testé contre 50 % (test
binomial exact bilatéral).
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from src.reliability.run_dir import RunDirError, input_dir, reports_dir, resolve_run_dir

REPORT_NAME = "position_bias.json"
Z_95 = 1.959963984540054


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_pairwise(source: str | Path | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Charge des résultats pairwise depuis une liste, un fichier ou un dossier."""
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


def wilson_interval(
    successes: int, n: int, z: float = Z_95
) -> tuple[float, float] | None:
    """Intervalle de Wilson d'une proportion, ou None si n == 0."""
    if n == 0:
        return None
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4))


def _rate(successes: int, n: int) -> dict[str, Any]:
    return {
        "count": successes,
        "n": n,
        "rate": round(successes / n, 4) if n else None,
        "ci95": wilson_interval(successes, n),
    }


def _pair_key(record: dict[str, Any]) -> tuple[str, str]:
    pair = (
        record.get("pair")
        or record.get("models")
        or list(record.get("positions") or {})
    )
    return tuple(sorted(str(m) for m in pair))  # type: ignore[return-value]


def _shown_in_a(record: dict[str, Any]) -> str | None:
    if record.get("model_a") is not None:
        return str(record["model_a"])
    order = record.get("order")
    return str(order[0]) if order else None


def _flip_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Taux d'inversion calculé par paire (question, modèles) jugée dans les deux ordres."""
    groups: dict[tuple[str, tuple[str, str]], dict[str, dict[str, Any]]] = defaultdict(
        dict
    )
    for record in records:
        slot = "reversed" if record.get("reversed") else "normal"
        groups[(str(record.get("question_id")), _pair_key(record))][slot] = record

    flips = 0
    evaluated = 0
    for runs in groups.values():
        normal, inverted = runs.get("normal"), runs.get("reversed")
        if normal is None or inverted is None:
            continue
        agrees = normal.get("agrees")
        if agrees is None:
            if normal.get("status") != "success" or inverted.get("status") != "success":
                continue
            agrees = normal.get("winner") == inverted.get("winner")
        evaluated += 1
        flips += 0 if agrees else 1
    return _rate(flips, evaluated)


def _position_a_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Taux de victoire de la réponse affichée en A, hors égalités."""
    decided = [r for r in records if r.get("winner_position") in ("A", "B")]
    wins_a = sum(1 for r in decided if r["winner_position"] == "A")
    stats = _rate(wins_a, len(decided))
    stats["ties"] = sum(1 for r in records if r.get("winner_position") == "tie")
    stats["tie_rate"] = round(stats["ties"] / len(records), 4) if records else None
    stats["binom_p_vs_50"] = (
        round(float(binomtest(wins_a, len(decided), 0.5).pvalue), 6)
        if decided
        else None
    )
    return stats


def _group_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "comparisons": len(records),
        "flip": _flip_stats(records),
        "position_a_win": _position_a_stats(records),
    }


def _per_model(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pour chaque modèle : taux de victoire quand il est affiché en A puis en B."""
    counters: dict[str, dict[str, int]] = defaultdict(
        lambda: {"wins_a": 0, "n_a": 0, "wins_b": 0, "n_b": 0}
    )
    for record in records:
        if record.get("winner_position") not in ("A", "B"):
            continue
        model_a = _shown_in_a(record)
        for model in _pair_key(record):
            position = "a" if model == model_a else "b"
            counters[model][f"n_{position}"] += 1
            if record.get("winner_model") == model:
                counters[model][f"wins_{position}"] += 1

    result = {}
    for model, c in sorted(counters.items()):
        as_a = _rate(c["wins_a"], c["n_a"])
        as_b = _rate(c["wins_b"], c["n_b"])
        delta = (
            round(as_a["rate"] - as_b["rate"], 4)
            if as_a["rate"] is not None and as_b["rate"] is not None
            else None
        )
        result[model] = {
            "win_when_a": as_a,
            "win_when_b": as_b,
            "delta_a_minus_b": delta,
        }
    return result


def compute_position_bias(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Construit le rapport de biais de position (global et ventilations)."""
    used = [r for r in records if r.get("status") == "success"]
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in used:
        by_pair[" vs ".join(_pair_key(record))].append(record)
        by_type[str(record.get("question_type") or "unknown")].append(record)

    # Le taux d'inversion a besoin des deux ordres ; il est calculé sur tous les
    # enregistrements pour lire le drapeau `agrees` (qui ne vaut que si les deux
    # ordres ont réussi).
    flip_source = records
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "method": {
            "flip_rate": "share of (question, model pair) judged in both orders whose "
            "winners differ (from the `agrees` flag)",
            "position_a_win_rate": "share of non-tie verdicts won by the answer shown in A; "
            "expected 0.5 without bias",
            "ci": "Wilson 95%",
            "test": "exact two-sided binomial test against 0.5",
        },
        "summary": {
            "records_total": len(records),
            "records_used": len(used),
            "failed_excluded": len(records) - len(used),
        },
        "global": {
            "comparisons": len(used),
            "flip": _flip_stats(flip_source),
            "position_a_win": _position_a_stats(used),
        },
        "by_model_pair": {
            key: {
                **_group_stats(rows),
                "flip": _flip_stats(
                    [r for r in flip_source if " vs ".join(_pair_key(r)) == key]
                ),
            }
            for key, rows in sorted(by_pair.items())
        },
        "by_question_type": {
            key: {
                **_group_stats(rows),
                "flip": _flip_stats(
                    [
                        r
                        for r in flip_source
                        if str(r.get("question_type") or "unknown") == key
                    ]
                ),
            }
            for key, rows in sorted(by_type.items())
        },
        "by_model": _per_model(used),
    }


def save_report(report: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    return path


def run(
    run_dir: str | Path | None = None,
    *,
    pairwise: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Calcule le biais de position d'un run et écrit <run-dir>/reports/position_bias.json.

    ``run_dir`` vaut par défaut le run le plus récent de results/judge_runs/.
    ``pairwise`` et ``output_path`` permettent de surcharger les chemins.
    Lève RunDirError si le run ou son dossier pairwise/ est introuvable.
    """
    if pairwise is None or output_path is None:
        run_path = resolve_run_dir(run_dir)
        pairwise = pairwise if pairwise is not None else input_dir(run_path, "pairwise")
        output_path = (
            output_path
            if output_path is not None
            else reports_dir(run_path) / REPORT_NAME
        )
    report = compute_position_bias(load_pairwise(pairwise))
    report["inputs"] = {"pairwise": str(pairwise)}
    save_report(report, output_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Biais de position du juge pairwise.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="dossier du run (défaut : le plus récent de results/judge_runs/)",
    )
    args = parser.parse_args(argv)
    try:
        report = run(args.run_dir)
    except RunDirError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report["global"], ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "compute_position_bias",
    "load_pairwise",
    "main",
    "run",
    "save_report",
    "wilson_interval",
]


if __name__ == "__main__":
    # python -m src.reliability.position_bias [--run-dir results/judge_runs/<run-id>]
    sys.exit(main())
