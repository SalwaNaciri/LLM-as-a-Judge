"""Réévalue un petit sous-ensemble de réponses K fois avec le vrai juge.

À lancer manuellement (consomme des tokens, jamais depuis les tests) :

    python scripts/run_consistency.py --run-dir results/judge_runs/2026-12-17 --k 3 --limit 20
    python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17

Par défaut : le run le plus récent de results/judge_runs/, ses réponses
(<run-dir>/responses/) et les répétitions écrites dans <run-dir>/consistency/.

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
from src.reliability.consistency import (
    CONSISTENCY_DIRNAME,
    run,
    run_repeated_evaluations,
)
from src.reliability.run_dir import RunDirError, input_dir, resolve_run_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Évaluations répétées du juge (cohérence)"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="dossier du run (défaut : le plus récent de results/judge_runs/)",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=None,
        help="fichier de réponses (défaut : l'unique JSON de <run-dir>/responses/)",
    )
    parser.add_argument(
        "--questions", type=Path, default=ROOT / "data/benchmark/benchmark.json"
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument(
        "--limit", type=int, default=20, help="nombre de réponses réévaluées"
    )
    parser.add_argument("--question-ids", nargs="*", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args(argv)

    try:
        run_path = resolve_run_dir(args.run_dir)
        responses = args.responses
        if responses is None:
            files = sorted(input_dir(run_path, "responses").glob("*.json"))
            if len(files) != 1:
                print(
                    f"Erreur : plusieurs fichiers de réponses, choisissez --responses : {files}"
                )
                return 1
            responses = files[0]
    except RunDirError as exc:
        print(f"Erreur : {exc}")
        return 1
    output_dir = run_path / CONSISTENCY_DIRNAME

    try:
        client = LiteLLMJudgeClient()
    except ValueError as exc:
        print(f"Erreur : {exc}")
        return 1

    config = JudgeConfig(model=client.model, temperature=args.temperature)
    paths = run_repeated_evaluations(
        responses,
        args.questions,
        client,
        k=args.k,
        config=config,
        output_dir=output_dir,
        question_ids=args.question_ids,
        limit=args.limit,
    )
    for path in paths:
        print(f"répétition enregistrée : {path}")
    report = run(run_path, run_id=paths[0].name.rsplit("_rep", 1)[0])
    icc = report["icc_overall_score"]
    print(
        f"ICC(1,1) overall_score = {icc['value']} sur {icc['items']} réponses (k={icc['k']})"
    )
    print(f"réponses instables : {len(report['unstable_items'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
