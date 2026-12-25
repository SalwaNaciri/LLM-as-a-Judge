# Accord humain / juge — run 2026-12-17

Ce document compare la notation humaine à l'aveugle avec les notes du juge
sur le run `results/judge_runs/2026-12-17/`.

## 1. Données

- **Réponses** : 8 questions × 3 modèles (cohere, groq, zai) = 24 réponses.
- **Juge** : `groq/qwen/qwen3.8-27b`, `judge-v1`, prompt `judge-scoring-v2`,
  température 0.
- **Notation humaine** : une annotatrice (Chaimaa Fadil), à l'aveugle. La
  grille était mélangée avec un sel privé, sans nom de modèle ni note du juge.
  Elle a été validée (24/24) puis désanonymisée avec l'outil
  `scripts/human_rating.py`.
- **Fichier** : `results/human_ratings/human_ratings_chaimaa.json`.
- **Critères** : exactitude, pertinence, complétude, clarté, respect des
  consignes (1 à 5). Le score global est leur moyenne.

## 2. Résultats

### Accord par critère

| Critère | Spearman | Kappa pondéré (quadratique) | MAE | Accord exact |
|---|---|---|---|---|
| Exactitude | 0,72 | **0,92** | 0,21 | 79 % |
| Pertinence | — ¹ | 0,00 | 0,25 | 75 % |
| Complétude | 0,37 | 0,22 | 0,92 | 33 % |
| Clarté | 0,13 | 0,04 | 0,67 | 33 % |
| Consignes | — ¹ | 0,00 | 0,29 | 71 % |
| **Score global** | **0,55** | — | **0,45** | — |

¹ Non défini : le juge donne 5/5 aux 24 réponses (variance nulle).

### Moyennes

| | Exactitude | Pertinence | Complétude | Clarté | Consignes | Global |
|---|---|---|---|---|---|---|
| Humain | 4,42 | 4,75 | 3,96 | 4,29 | 4,71 | 4,42 |
| Juge | 4,62 | 5,00 | 4,79 | 4,96 | 5,00 | 4,88 |

### Score global moyen par modèle

| Modèle | Humain | Juge |
|---|---|---|
| cohere | 4,33 | 4,83 |
| groq | 4,45 | 4,97 |
| zai | 4,50 | 4,83 |

## 3. Lecture

- **Exactitude : bon accord.** Les deux réponses fausses à la question
  q023 (cohere a choisi C, zai a choisi A ; la bonne réponse est B) reçoivent
  1/5 du juge comme de l'humain.
- **Le juge est indulgent.** Il note 0,46 point plus haut en moyenne. Il donne
  5/5 en pertinence et en consignes à toutes les réponses, donc ces deux
  critères ne discriminent pas.
- **Complétude et clarté : accord faible.** Le juge ne pénalise presque pas
  les réponses longues et répétitives. Les plus grands écarts sont q018/cohere
  (humain 3,8, juge 5,0 : couches Silver et Gold peu distinguées) et
  q025/cohere (3,8 contre 5,0 : justification générique).
- **Erreurs non vues par le juge.** q012/groq donne un exemple faux
  (« Bonjour le monde » compté avec 5 voyelles au lieu de 6) : exactitude 5
  pour le juge, 4 pour l'humain. q018/groq est coupée à la fin : 4,8 pour le
  juge.
- **Classement des modèles.** Le juge place groq premier ; l'humain place zai
  premier, avec des écarts faibles (0,17 point au plus).

## 4. Limites

- **Un seul annotateur** : on ne peut pas mesurer l'accord entre humains.
- **24 réponses seulement** : c'est une vérification du pipeline, pas une
  estimation fiable. Les coefficients ont de larges intervalles de confiance.
- **Effet plafond** : la plupart des notes valent 4 ou 5, ce qui écrase le
  Spearman et le kappa.
- **Étape suivante** : noter l'échantillon de 30 questions tiré par l'outil
  de notation (PR #28) avec au moins deux annotateurs.
