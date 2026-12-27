# Démo du dashboard (3 minutes)

Script de la démo en direct pour la soutenance, sur le run
`results/judge_runs/2026-12-17/`. Le dashboard lit uniquement des fichiers
locaux : pas de clé API, pas d'appel réseau.

## Avant la soutenance

À faire une fois, depuis la racine du dépôt, environnement virtuel activé.

1. Le run doit contenir `responses/`, `evaluations/`, `pairwise/` et
   `rankings/` (dossier du run partagé par Salwa).
2. Générer les rapports de fiabilité (quelques secondes, sans API) :

   ```bash
   python -m src.reliability.human_agreement --run-dir results/judge_runs/2026-12-17 \
       --human results/human_ratings/human_ratings_chaimaa.json
   python -m src.reliability.position_bias   --run-dir results/judge_runs/2026-12-17
   python -m src.reliability.verbosity_bias  --run-dir results/judge_runs/2026-12-17
   ```

3. Lancer le dashboard et vérifier les cinq sections :

   ```bash
   streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
   ```

4. Garder l'onglet ouvert. En cas de problème réseau ou de machine, montrer les
   captures d'écran de secours (une par section).

## Déroulé

| Temps | Section | Ce qu'on montre | Ce qu'on dit |
| --- | --- | --- | --- |
| 0:00 | Barre latérale | Le run `2026-12-17`, le menu « Données », les filtres | « Le dashboard lit un run du juge sur le disque. On peut changer de run et filtrer par catégorie, type de question et modèle. » |
| 0:20 | Vue d'ensemble | Jeu de données et exécutions du run | « Trois modèles reçoivent les mêmes questions ; chaque réponse est notée par le juge. » |
| 0:50 | Comparaison des modèles | Scores par critère, latence et graphique qualité / latence / coût | « Les notes du juge sont proches de 5 : il discrimine peu. groq est le plus rapide, zai de loin le plus lent. » |
| 1:15 | Détails | Choisir `q023`, montrer les trois réponses et la justification du juge | « Ici cohere et zai se trompent : la bonne réponse est B. Le juge leur donne 1/5 en exactitude, comme l'annotatrice. » |
| 1:45 | Fiabilité du juge, onglet « Accord humain/juge » | Kappa par critère | « Accord très fort sur l'exactitude (kappa 0,92), faible sur la complétude et la clarté. Le juge note 0,45 point plus haut que l'humain. » |
| 2:10 | Onglet « Biais de position » | Taux de changement de verdict | « Inverser l'ordre A/B ne change le verdict que dans 2 paires sur 24 : pas de biais de position. » |
| 2:25 | Onglet « Biais de verbosité » | Nuage longueur/score et résultat par paires | « En notation seule, la longueur ne joue pas. En comparaison par paires, la réponse la plus longue gagne 71 % des verdicts (p = 0,029). » |
| 2:45 | Classement | Victoires / égalités / défaites | « groq est premier, cohere dernier sans aucune victoire : c'est aussi le modèle le plus court, ce qui rejoint le biais de verbosité. » |

## Questions possibles

- **Pourquoi l'onglet « Cohérence » est vide ?** Chaque réponse n'a été
  évaluée qu'une fois sur ce run. Le test se lance avec
  `scripts/run_consistency.py` (appels réels au juge), puis
  `python -m src.reliability.consistency`.
- **Que se passe-t-il si un rapport manque ou est cassé ?** L'onglet affiche
  un avertissement avec le nom du fichier et la commande qui le régénère, au
  lieu de faire planter l'application.
- **Pourquoi une seule annotatrice ?** C'est une vérification du pipeline
  sur 24 réponses. L'étape suivante est de noter l'échantillon de 30 questions
  avec au moins deux annotateurs.
