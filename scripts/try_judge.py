"""Script manuel pour tester le vrai juge litellm.

Il évalue les 6 réponses de results/responses/sample_responses.json avec les
questions de tests/fixtures/sample_questions.json, puis affiche les scores.
À lancer manuellement (jamais depuis la suite de tests) :

    python scripts/try_judge.py

Le modèle est lu dans JUDGE_MODEL (.env ou environnement).
"""

import sys
from pathlib import Path

# Ajoute la racine du projet au chemin pour que "from src.judge..." fonctionne
# quand le script est lancé directement avec "python scripts/try_judge.py".
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.judge.client import LiteLLMJudgeClient  # noqa: E402
from src.judge.evaluator import SCORE_KEYS, JudgeConfig, evaluate_file  # noqa: E402


def format_scores(evaluation: dict) -> str:
    """Formate les 5 scores sur une seule ligne."""
    return ", ".join(f"{key}={evaluation.get(key)}" for key in SCORE_KEYS)


def main() -> int:
    try:
        client = LiteLLMJudgeClient()
    except ValueError as exc:
        # Cas typique : JUDGE_MODEL absent. Message clair, pas de traceback.
        print(f"Erreur : {exc}")
        return 1

    config = JudgeConfig(model=client.model, temperature=0.0)
    evaluations = evaluate_file(
        ROOT / "results/responses/sample_responses.json",
        ROOT / "tests/fixtures/sample_questions.json",
        client,
        config=config,
        output_path=ROOT / "results/evaluations/try_judge_output.json",
    )

    print(f"Modèle juge : {client.model}")
    print(f"Nombre d'évaluations : {len(evaluations)}")

    for evaluation in evaluations:
        print("-" * 70)
        print(
            f"Question : {evaluation['question_id']} | "
            f"modèle candidat : {evaluation['model']}"
        )
        print(f"Scores : {format_scores(evaluation)}")
        print(f"overall_score : {evaluation['overall_score']}")
        print(f"status : {evaluation['status']} | attempts : {evaluation['attempts']}")
        print(f"justification : {evaluation['justification']}")

    if client.last_usage is not None:
        print("-" * 70)
        print(
            "Tokens du dernier appel : "
            f"entrée={client.last_usage.get('input_tokens')}, "
            f"sortie={client.last_usage.get('output_tokens')}, "
            f"total={client.last_usage.get('total_tokens')}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
