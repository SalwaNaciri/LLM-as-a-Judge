# Projet : Banc d'essai automatisé de LLM par jugement de modèle (LLM-as-a-Judge)

## Contexte
Projet de fin de module Machine Learning & Deep Learning, Master Big Data & Cloud Computing (BD2C), FSAC, Université Hassan II Casablanca. Projet noté en groupe. Équipe de 3 personnes, durée 4 semaines, niveau d'ambition « advanced ».

## Problème
Plusieurs LLM peuvent répondre aux mêmes questions. Les comparer à la main est long et subjectif. Le projet construit un système qui :
1. envoie les mêmes questions à plusieurs LLM candidats (via API),
2. mesure la latence, les tokens et le coût,
3. fait évaluer les réponses par un LLM juge distinct des candidats,
4. étudie scientifiquement la fiabilité de ce juge,
5. présente les résultats dans un dashboard Streamlit.

## Questions de recherche
- RQ1 : quel LLM fournit les réponses de meilleure qualité ?
- RQ2 : quel LLM offre le meilleur compromis qualité / latence / coût ?
- RQ3 : dans quelle mesure le juge est-il fiable ?
- RQ4 : quels biais influencent l'évaluation automatique ?

## Périmètre
- 3 LLM candidats + 1 LLM juge (distinct des candidats), tous via API.
- 100 à 200 questions, 5 catégories (Knowledge, Reasoning, Coding, Mathematics, Big Data), niveaux de difficulté easy/medium/hard.
- Évaluation par critères (exactitude, pertinence, complétude, clarté, respect des consignes, chacun /5, score global = moyenne) et comparaison par paires (pairwise) avec ordre randomisé.
- 30 questions notées manuellement par les humains de l'équipe (référence humaine).
- Expériences de fiabilité : accord humain/juge (Spearman, kappa pondéré, MAE), position bias, verbosity bias, cohérence. Self-preference et robustesse seulement s'il reste du temps.

## Stack technique
Python (venv `.venv`), pandas, numpy, scipy, scikit-learn, python-dotenv, requests, tqdm, Streamlit, Plotly, Jupyter, pytest. SDK des fournisseurs d'API à ajouter selon le choix des modèles. Stockage : fichiers JSON/CSV au début (PostgreSQL et FastAPI seulement si le temps le permet).

## Structure du dépôt
```
data/raw, data/processed
notebooks/
src/models/      (base.py : interface LLMClient, un adaptateur par fournisseur)
src/benchmark/   (runner.py, metrics.py)
src/judge/       (evaluator.py, prompts.py, pairwise.py)
src/reliability/ (human_agreement.py, position_bias.py, verbosity_bias.py, consistency.py)
src/database/
backend/main.py
dashboard/app.py
results/responses, results/evaluations, results/reports
tests/
```

## Contrat de données
Question : `{id, category, question, reference_answer, difficulty}`.
Réponse d'un modèle : `{question_id, model, response, latency_s, input_tokens, output_tokens, cost_usd, status, params}`.
Évaluation du juge : `{question_id, model, accuracy, relevance, completeness, clarity, instruction_following, overall_score, justification, judge_version}`.

## Organisation de l'équipe
- Membre A : dataset + Model Runner (`data/`, `src/models/`, `src/benchmark/`)
- Membre B : juge LLM (`src/judge/`)
- Membre C : fiabilité + dashboard (`src/reliability/`, `dashboard/`, notebooks)

## Règles de travail
- Environnement : Windows, terminal Git Bash, Python venv dans `.venv` (activation : `source .venv/Scripts/activate`).
- Git : branche `main` protégée, une branche par issue (`feature/<n°>-<nom>`), Pull Request relue par un autre membre, commits `feat:` / `fix:` / `docs:`.
- Ne jamais committer `.env`, `.venv`, ni de clés API. Utiliser `.env` + `.env.example`.
- Reproductibilité : enregistrer les versions de modèles, paramètres de génération, tarifs avec leur date, version du juge.
- Latence : répéter les mesures et utiliser médiane et percentiles.
- Le juge ne doit pas récompenser la longueur ; il renvoie du JSON valide uniquement.

## Priorités
Qualité du protocole expérimental et fiabilité du juge avant l'interface. Prototype de bout en bout d'abord : 1 question → 3 modèles → juge → scores → tableau.