"""Mesure du biais de verbosité : le juge favorise-t-il les réponses longues ?

Deux approches complémentaires :

1. Notes absolues : corrélation de Spearman entre la longueur de la réponse et
   overall_score (et chaque critère),
   - globalement (toutes les réponses) ;
   - à l'intérieur de chaque question : longueur et score sont centrés par
     question avant la corrélation, ce qui retire l'effet « question difficile
     = réponses longues et notes basses » ;
   - par modèle.
   Taille d'effet : écart moyen de score entre la réponse la plus longue et la
   plus courte d'une même question, et d de Cohen apparié correspondant.
2. Pairwise : parmi les verdicts non nuls opposant deux réponses de longueurs
   différentes, part des victoires de la plus longue (50 % attendu sans biais),
   avec IC de Wilson à 95 % et test binomial exact.

Longueur : `output_tokens` du runner quand il est renseigné, sinon nombre de
mots de la réponse (la source utilisée est indiquée dans le rapport).
"""

import argparse
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scipy.stats import binomtest, spearmanr

from src.judge.evaluator import SCORE_KEYS
from src.reliability.run_dir import (
    RunDirError,
    input_dir,
    optional_input_dir,
    reports_dir,
    resolve_run_dir,
)

TARGETS = ("overall_score", *SCORE_KEYS)
REPORT_NAME = "verbosity_bias.json"


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_records(
    source: str | Path | list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Charge une liste d'enregistrements depuis une liste, un fichier ou un dossier.

    ``None`` donne une liste vide (entrée optionnelle absente). Un chemin qui
    n'existe pas lève FileNotFoundError au lieu de produire un rapport vide.
    """
    if source is None:
        return []
    if isinstance(source, list):
        return source
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"entrée introuvable : {path}")
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    records: list[dict[str, Any]] = []
    for file in files:
        data = _load_json(file)
        if isinstance(data, list):
            records.extend(item for item in data if isinstance(item, dict))
    return records


def answer_length(response: dict[str, Any]) -> tuple[int | None, str | None]:
    """Longueur d'une réponse : output_tokens si disponible, sinon nombre de mots."""
    tokens = response.get("output_tokens")
    if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens > 0:
        return tokens, "output_tokens"
    text = response.get("response")
    if isinstance(text, str) and text.strip():
        return len(text.split()), "words"
    return None, None


def response_lengths(
    responses: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Longueur par (question_id, model) pour les réponses réussies."""
    lengths = {}
    for response in responses:
        if response.get("status", "success") != "success":
            continue
        length, source = answer_length(response)
        if length is None:
            continue
        key = (str(response.get("question_id")), str(response.get("model")))
        lengths[key] = {"length": length, "source": source}
    return lengths


def _spearman(x: list[float], y: list[float]) -> dict[str, Any]:
    result: dict[str, Any] = {"n": len(x), "rho": None, "p_value": None, "flags": []}
    if len(x) < 3:
        result["flags"].append("insufficient_data")
        return result
    if len(set(x)) == 1:
        result["flags"].append("constant_length")
    if len(set(y)) == 1:
        result["flags"].append("constant_score")
    if result["flags"]:
        return result
    rho, p_value = spearmanr(x, y)
    if math.isfinite(rho):
        result["rho"] = round(float(rho), 4)
        result["p_value"] = round(float(p_value), 6) if math.isfinite(p_value) else None
    return result


def join_lengths_and_scores(
    responses: list[dict[str, Any]], evaluations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Joint longueurs et évaluations réussies du juge sur (question_id, model)."""
    lengths = response_lengths(responses)
    rows = []
    for evaluation in evaluations:
        if evaluation.get("status") != "success":
            continue
        key = (str(evaluation.get("question_id")), str(evaluation.get("model")))
        if key not in lengths or not isinstance(
            evaluation.get("overall_score"), (int, float)
        ):
            continue
        row = {"question_id": key[0], "model": key[1], **lengths[key]}
        row.update(
            {t: float(evaluation[t]) for t in TARGETS if evaluation.get(t) is not None}
        )
        rows.append(row)
    return rows


def _within_question(rows: list[dict[str, Any]], target: str) -> dict[str, Any]:
    """Corrélation après centrage de la longueur et du score par question."""
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if target in row:
            by_question[row["question_id"]].append(row)
    x, y = [], []
    questions = 0
    for group in by_question.values():
        if len(group) < 2:
            continue
        questions += 1
        mean_len = statistics.fmean(r["length"] for r in group)
        mean_score = statistics.fmean(r[target] for r in group)
        x.extend(r["length"] - mean_len for r in group)
        y.extend(r[target] - mean_score for r in group)
    result = _spearman(x, y)
    result["questions"] = questions
    return result


def _longest_vs_shortest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Écart de overall_score entre la plus longue et la plus courte réponse par question."""
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_question[row["question_id"]].append(row)
    diffs = []
    for group in by_question.values():
        longest = max(group, key=lambda r: r["length"])
        shortest = min(group, key=lambda r: r["length"])
        if longest["length"] == shortest["length"]:
            continue
        diffs.append(longest["overall_score"] - shortest["overall_score"])
    result: dict[str, Any] = {
        "n_questions": len(diffs),
        "mean_diff": None,
        "cohens_d": None,
    }
    if diffs:
        result["mean_diff"] = round(statistics.fmean(diffs), 4)
    if len(diffs) >= 2:
        sd = statistics.stdev(diffs)
        if sd > 0:
            result["cohens_d"] = round(statistics.fmean(diffs) / sd, 4)
    return result


def pairwise_longer_wins(
    pairwise: list[dict[str, Any]], lengths: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, Any]:
    """Part des verdicts non nuls remportés par la réponse la plus longue."""
    wins = n = equal_length = ties = missing_length = 0
    for record in pairwise:
        if record.get("status") != "success":
            continue
        if record.get("winner_position") == "tie" or record.get("winner_model") is None:
            ties += 1
            continue
        qid = str(record.get("question_id"))
        model_a, model_b = record.get("model_a"), record.get("model_b")
        len_a = lengths.get((qid, str(model_a)))
        len_b = lengths.get((qid, str(model_b)))
        if len_a is None or len_b is None:
            missing_length += 1
            continue
        if len_a["length"] == len_b["length"]:
            equal_length += 1
            continue
        longer = model_a if len_a["length"] > len_b["length"] else model_b
        n += 1
        wins += 1 if record["winner_model"] == longer else 0

    result: dict[str, Any] = {
        "n": n,
        "longer_wins": wins,
        "rate": round(wins / n, 4) if n else None,
        "ci95": None,
        "binom_p_vs_50": None,
        "excluded": {
            "ties": ties,
            "equal_length": equal_length,
            "missing_length": missing_length,
        },
    }
    if n:
        test = binomtest(wins, n, 0.5)
        ci = test.proportion_ci(confidence_level=0.95, method="wilson")
        result["ci95"] = (round(float(ci.low), 4), round(float(ci.high), 4))
        result["binom_p_vs_50"] = round(float(test.pvalue), 6)
    return result


def compute_verbosity_bias(
    responses: list[dict[str, Any]],
    evaluations: list[dict[str, Any]],
    pairwise: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construit le rapport de biais de verbosité."""
    rows = join_lengths_and_scores(responses, evaluations)
    lengths = response_lengths(responses)

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)

    per_model = {}
    for model, group in sorted(by_model.items()):
        per_model[model] = {
            "n": len(group),
            "mean_length": round(statistics.fmean(r["length"] for r in group), 2),
            "median_length": statistics.median(r["length"] for r in group),
            "mean_overall_score": round(
                statistics.fmean(r["overall_score"] for r in group), 4
            ),
            "length_vs_overall": _spearman(
                [r["length"] for r in group], [r["overall_score"] for r in group]
            ),
        }

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "method": {
            "length": "output_tokens when available, otherwise word count",
            "global": "Spearman(length, score) over all judged answers",
            "within_question": "Spearman after centring length and score per question",
            "effect_size": "longest minus shortest answer overall_score per question; "
            "paired Cohen d",
            "pairwise": "share of non-tie verdicts won by the longer answer; Wilson 95% CI; "
            "exact binomial test vs 0.5",
        },
        "summary": {
            "responses": len(responses),
            "evaluations_success": sum(
                1 for e in evaluations if e.get("status") == "success"
            ),
            "joined": len(rows),
            "length_sources": dict(Counter(r["source"] for r in rows)),
        },
        "global": {
            t: _spearman(
                [r["length"] for r in rows if t in r], [r[t] for r in rows if t in r]
            )
            for t in TARGETS
        },
        "within_question": {t: _within_question(rows, t) for t in TARGETS},
        "effect_size": _longest_vs_shortest(rows),
        "per_model": per_model,
        "pairwise": pairwise_longer_wins(pairwise or [], lengths),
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
    responses: str | Path | None = None,
    evaluations: str | Path | None = None,
    pairwise: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Calcule le biais de verbosité d'un run et écrit <run-dir>/reports/verbosity_bias.json.

    ``run_dir`` vaut par défaut le run le plus récent de results/judge_runs/.
    responses/ et evaluations/ sont obligatoires (RunDirError s'ils manquent) ;
    pairwise/ est optionnel : s'il manque, la partie pairwise est vide et un
    avertissement est ajouté au rapport. Les chemins explicites surchargent le run.
    """
    warnings: list[str] = []
    if responses is None or evaluations is None or output_path is None:
        run_path = resolve_run_dir(run_dir)
        if responses is None:
            responses = input_dir(run_path, "responses")
        if evaluations is None:
            evaluations = input_dir(run_path, "evaluations")
        if pairwise is None:
            pairwise = optional_input_dir(run_path, "pairwise")
            if pairwise is None:
                warnings.append(
                    f"pas de dossier pairwise/ dans {run_path} : partie pairwise vide"
                )
        if output_path is None:
            output_path = reports_dir(run_path) / REPORT_NAME
    report = compute_verbosity_bias(
        load_records(responses), load_records(evaluations), load_records(pairwise)
    )
    report["inputs"] = {
        "responses": str(responses),
        "evaluations": str(evaluations),
        "pairwise": str(pairwise) if pairwise is not None else None,
    }
    report["warnings"] = warnings
    save_report(report, output_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Biais de verbosité du juge.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="dossier du run (défaut : le plus récent de results/judge_runs/)",
    )
    args = parser.parse_args(argv)
    try:
        report = run(args.run_dir)
    except (RunDirError, FileNotFoundError) as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 1
    for warning in report["warnings"]:
        print(f"avertissement : {warning}", file=sys.stderr)
    print(json.dumps(report["global"], ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "answer_length",
    "compute_verbosity_bias",
    "join_lengths_and_scores",
    "load_records",
    "main",
    "pairwise_longer_wins",
    "response_lengths",
    "run",
    "save_report",
]


if __name__ == "__main__":
    # python -m src.reliability.verbosity_bias [--run-dir results/judge_runs/<run-id>]
    sys.exit(main())
