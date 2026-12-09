"""Réévalue un petit sous-ensemble de réponses K fois avec le vrai juge.

À lancer manuellement (consomme des tokens, jamais depuis les tests) :

    python scripts/run_consistency.py --responses results/responses/<fichier>.json \
        --k 3 --limit 20
    python -m src.reliability.consistency   # analyse des répétitions enregistrées

Le modèle juge est lu dans JUDGE_MODEL (.env ou environnement).
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.judge.client import LiteLLMJudgeClient
from src.judge.evaluator import JudgeConfig
from src.reliability.consistency import DEFAULT_RUNS_DIR, run, run_repeated_evaluations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Évaluations répétées du juge (cohérence)"
    )
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "data/benchmark/benchmark.json"
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument(
        "--limit", type=int, default=20, help="nombre de réponses réévaluées"
    )
    parser.add_argument("--question-ids", nargs="*", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUNS_DIR)
    args = parser.parse_args(argv)

    try:
        client = LiteLLMJudgeClient()
    except ValueError as exc:
        print(f"Erreur : {exc}")
        return 1

    config = JudgeConfig(model=client.model, temperature=args.temperature)
    paths = run_repeated_evaluations(
        args.responses,
        args.questions,
        client,
        k=args.k,
        config=config,
        output_dir=args.output_dir,
        question_ids=args.question_ids,
        limit=args.limit,
    )
    for path in paths:
        print(f"répétition enregistrée : {path}")
    report = run(args.output_dir)
    icc = report["icc_overall_score"]
    print(
        f"ICC(1,1) overall_score = {icc['value']} sur {icc['items']} réponses (k={icc['k']})"
    )
    print(f"réponses instables : {len(report['unstable_items'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
