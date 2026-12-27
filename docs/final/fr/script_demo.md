# Script de démonstration — LLM-as-a-Judge

**Format :** visite guidée en direct avec diapositives, vérifications CLI hors ligne et tableau de bord Streamlit  
**Durée cible :** 10–12 minutes, plus questions-réponses  
**Mode :** hors ligne, à partir de l'exécution pilote enregistrée ; aucun appel API au fournisseur et aucune clé API affichée  
**Diaporama :** `docs/final/fr/slides.pptx` (15 diapositives)  
**Rapport :** `docs/final/fr/rapport.md` / `docs/final/fr/rapport.docx`  
**Exécution pilote :** `results/judge_runs/2026-12-17/`

> La démo lit uniquement des fichiers locaux. Ne **pas** ouvrir `.env`, imprimer de variables d'environnement, ni exécuter `scripts/run_judge_real.py --real`, `scripts/test_candidate_apis.py`, `scripts/try_judge.py` ou `scripts/run_consistency.py` pendant la démo ; ces commandes peuvent déclencher des appels API payants.

## 1. Avant la démo (T-15 minutes)

Depuis la racine du dépôt, activer l'environnement virtuel :

```bash
# Git Bash
source .venv/Scripts/activate

# PowerShell
.venv\Scripts\Activate.ps1
```

Confirmer que les artefacts pilotes locaux existent :

```bash
ls results/judge_runs/2026-12-17/manifest.json
ls results/judge_runs/2026-12-17/responses/judge_subset.json
ls results/judge_runs/2026-12-17/evaluations/evaluations_judge_subset.json
ls results/judge_runs/2026-12-17/pairwise/pairwise_judge_subset.json
ls results/judge_runs/2026-12-17/rankings/ranking_judge_subset.json
ls results/judge_runs/2026-12-17/reports/human_agreement.json
ls results/judge_runs/2026-12-17/reports/position_bias.json
ls results/judge_runs/2026-12-17/reports/verbosity_bias.json
ls results/human_ratings/human_ratings_chaimaa.json
```

- [ ] Exécuter une fois la validation du benchmark et confirmer le message de succès :

```bash
python scripts/validate_benchmark.py
```

- [ ] Répéter les trois commandes de fiabilité hors ligne de la section 4 ; elles régénèrent les fichiers JSON locaux avec les mêmes valeurs.
- [ ] Confirmer que `http://localhost:8501` est libre ou savoir quel port Streamlit choisira.
- [ ] Fermer les notifications ; régler la police du terminal à au moins 16 pt ; ouvrir le navigateur à 100 % et masquer les favoris s'ils distraient.
- [ ] Garder `docs/final/fr/rapport.md` ou `docs/final/fr/rapport.docx` ouvert comme solution de repli si le tableau de bord est lent.
- [ ] Ne pas pré-ouvrir `results/test_run_3q.json` pendant la présentation ; il n'est nécessaire que pour rejouer la commande réelle du juge, pas pour les analyses de fiabilité ni pour le tableau de bord. La plupart des fichiers générés sous `results/` sont ignorés par Git et doivent être présents localement.

## 2. Déroulé

| Temps | Segment | Diapositives | Action / message |
| --- | --- | --- | --- |
| 0:00–1:00 | Ouverture et problème | 1–2 | Équipe, objectif du projet, quatre questions de recherche. |
| 1:00–2:15 | Architecture et jeu de données | 3–4 | Pipeline à cinq couches ; exécuter `validate_benchmark.py` ; 220 questions, 110/110 EN/FR. |
| 2:15–3:45 | Modèles et conception du juge | 5–6 | Trois candidats + un juge distinct ; cinq critères ; JSON strict et défenses anti-injection ; par paires dans les deux ordres. |
| 3:45–4:45 | Protocole pilote | 7 | 8 questions × 3 modèles = 24 réponses ; 72 appels prévus ; notation humaine en aveugle ; réserve d'évaluateur unique. |
| 4:45–6:15 | Qualité et compromis | 8–9 | Juge : groq premier ; par paires groq > zai > cohere ; écart de latence ; coût incomplet. |
| 6:15–7:45 | Fiabilité et biais | 10–11 | Accord sur l'exactitude fort, global modéré ; indulgence +0,45 ; pas de biais de position clair ; signal de longueur par paires. |
| 7:45–8:30 | Synthèse | 12 | Réponses QR1–QR4 avec la réserve du pilote. |
| 8:30–10:30 | CLI hors ligne et tableau de bord | 11 → tableau de bord → 15 | Exécuter les commandes de fiabilité, montrer les sections Streamlit. |
| 10:30–11:30 | Fine-tuning LoRA, limites, conclusion | 13–15 | Résultat LoRA final sur 448 exemples de validation ; prochaines étapes ; clôture. |
| 11:30–12:00 | Questions | 15 | Utiliser les réponses de secours ci-dessous. |

## 3. Discours détaillé

### 0:00–1:00 — Ouverture et problème (diapositives 1–2)

- Présenter l'équipe et le projet : comparer plusieurs LLM à la main est lent et subjectif.
- Énoncer le dispositif : trois modèles candidats plus un juge séparé, notés sur cinq critères et comparés par paires, puis testés pour leur fiabilité et leurs biais.
- Pointer les quatre QR : meilleure qualité, meilleur compromis qualité/latence/coût, fiabilité du juge et biais.

### 1:00–2:15 — Architecture et jeu de données (diapositives 3–4)

- Parcourir de gauche à droite les cinq couches : benchmark → runner de modèles → juge LLM → fiabilité → tableau de bord.
- Souligner les contrats de données : fichiers JSON/CSV, chunks reprenables, aucune base de données requise ; prompts en français, clés JSON en anglais, justifications dans la langue de la question.
- Exécuter :

```bash
python scripts/validate_benchmark.py
```

Résultat attendu : `BENCHMARK VALIDATION SUCCESSFUL`, avec 220 questions, 110 en anglais / 110 en français, 200 EU-MMLU et 20 questions personnalisées.

- Pointer les 12 catégories et les questions personnalisées Big Data/raisonnement/coding/connaissances générales.
- Clarifier que l'échantillon humain de 30 questions est défini séparément ; la notation humaine pilote a porté sur les 24 réponses jugées.

### 2:15–3:45 — Modèles et conception du juge (diapositives 5–6)

- Lire les quatre identifiants : trois candidats (`groq/openai/gpt-oss-120b`, `zai/glm-4.5-flash`, `cohere/command-r7b-12-2024`) et un juge séparé (`groq/qwen/qwen3.8-27b`).
- Noter les paramètres figés : temperature 0,0, max_tokens 1024 et 0 tentative du juge dans le manifeste pilote.
- Expliquer les cinq critères notés de 1 à 5 ; le score global est calculé dans le code comme leur moyenne.
- Insister sur les garde-fous : validation JSON stricte, données échappées en HTML dans des balises explicites, règle anti-injection de prompt, ancrage sur la réponse de référence, comparaison par paires dans les deux ordres et classement fusionné pour éviter le double comptage.

### 3:45–4:45 — Protocole pilote (diapositive 7)

- Indiquer l'échantillon : 8 questions éligibles sur 20 sélectionnées avec la graine 42 ; 24 réponses (6 ouvertes + 2 QCM ; 4 EN + 4 FR).
- 72 appels prévus = 24 notations + 48 par paires (8 × 3 paires × 2 ordres) ; les 24 évaluations et les 48 enregistrements par paires ont tous réussi.
- Expliquer le flux humain en aveugle : aucun nom de modèle, aucun score ni justification du juge, identifiants mélangés avec un sel privé, mêmes cinq critères.
- Être explicite sur la limite : un seul évaluateur (`chaimaa`), donc l'accord inter-évaluateurs ne peut pas être mesuré.

### 4:45–6:15 — Qualité et compromis (diapositives 8–9)

- Scores globaux moyens du juge : groq 4,975, cohere 4,825, zai 4,825 ; l'exactitude sépare le plus (groq 5,000, zai 4,500, cohere 4,375).
- Effet plafond : pertinence et respect des consignes valent 5/5 pour chaque réponse.
- Classement par paires : groq > zai > cohere ; deux comparaisons groq–zai incohérentes sont comptées comme des égalités.
- Latence : groq 1,37 s, cohere 4,23 s, zai 65,90 s en moyenne ; groq est environ 48× plus rapide que zai.
- Coût : seul cohere possède un coût enregistré (moyenne 0,000070 $) ; groq est `null` et zai vaut `0.0`. Aucun tableau de tarifs daté n'est enregistré, la QR2 ne peut donc pas être tranchée sur le coût.
- Noter que la latence a été mesurée une fois par réponse ; les percentiles nécessitent des mesures répétées.

### 6:15–7:45 — Fiabilité et biais (diapositives 10–11)

- L'accord humain/juge porte sur 24 réponses, 8 questions et 1 évaluateur :
  - Exactitude : Spearman ρ = 0,72, κ pondéré quadratique = 0,92, MAE = 0,21.
  - Global : Spearman ρ = 0,55, κ pondéré quadratique = 0,23, MAE = 0,45.
- Indulgence du juge : score global moyen 4,875 contre 4,425 pour l'humain (+0,45) ; le juge est plus élevé sur chaque critère.
- L'accord sur l'exactitude est porté par les deux réponses erronées à q023 (cohere C et zai A ; bonne option B), toutes deux notées 1 en exactitude par le juge.
- Biais de position : 2/24 inversions de verdict (8,3 %), taux de victoire de la position A 15/31 = 48,4 %, p = 1,0 ; les intervalles sont larges et les deux inversions concernent groq–zai.
- Verbosité : la corrélation individuelle n'est pas positive (ρ = −0,145, p = 0,499) ; ρ intra-question = 0,014. Dans les comparaisons par paires, la réponse la plus longue l'emporte sur 22/31 verdicts hors égalité = 71,0 % (p = 0,029 ; IC [53,4 %, 83,9 %]).
- La cohérence n'est pas mesurée : aucune évaluation répétée n'existe. L'implémentation est prête mais nécessite `scripts/run_consistency.py`, qui déclenche des appels API.
- Conclure par la réserve : ce sont des signaux pilotes qui valident le pipeline, pas des estimations stables de biais.

### 7:45–8:30 — Synthèse (diapositive 12)

- QR1 : le juge favorise groq ; l'humain favorise zai avec de faibles écarts ; échantillon trop petit pour trancher la question.
- QR2 : groq mène sur la vitesse et le score du juge ; le coût reste non résolu ; pas de compromis final.
- QR3 : accord sur l'exactitude fort, accord global modéré, juge indulgent ; cohérence manquante.
- QR4 : pas de biais de position clair ; l'effet de longueur par paires est le principal signal de biais ; les effets plafond limitent la discrimination.

## 4. CLI hors ligne et tableau de bord en direct

### 4.1 Régénérer les rapports de fiabilité

```bash
python -m src.reliability.human_agreement \
    --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json

python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
```

- L'option explicite `--human results/human_ratings/human_ratings_chaimaa.json` est requise ; le chemin par défaut de la CLI, `results/human_ratings/human_ratings.json`, n'existe pas.
- Pointer les nombres rapportés tels qu'ils apparaissent : exactitude ρ 0,72 / κ 0,92 / MAE 0,21 ; global ρ 0,55 / κ 0,23 / MAE 0,45 ; inversion de position 8,3 % et position A 48,4 % ; part de la réponse la plus longue par paires 71,0 %.

Vérification négative facultative et honnête :

```bash
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17
```

Cette commande s'arrête avec une explication (code de sortie 1) demandant des évaluations répétées produites par `scripts/run_consistency.py`. La présenter comme une lacune connue (non mesurée dans ce pilote), puis passer à la suite ; ne pas exécuter le script de cohérence qui appelle l'API.

### 4.2 Lancer le tableau de bord

```bash
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

Ouvrir l'URL affichée par Streamlit (généralement `http://localhost:8501`). L'interface est en français ; les sections de la barre latérale et les points de démonstration sont :

1. **Vue d'ensemble (Overview) :** 220 questions du benchmark, 24 réponses, 24 évaluations réussies ; confirmer que l'exécution sélectionnée est `2026-12-17`.
2. **Comparaison des modèles (Model comparison) :** panneaux scores du juge, latence et coût. Noter le coût manquant pour groq et nul pour zai ; utiliser la vue compromis pour montrer pourquoi la QR2 n'est pas définitive.
3. **Détails (Details) :** filtrer ou rechercher q023 pour montrer les deux réponses incorrectes (cohere C, zai A ; bonne option B) ; inspecter éventuellement q018/cohere pour l'écart juge/humain.
4. **Fiabilité du juge (Judge reliability) :** onglets *Accord humain/juge*, *Biais de position*, *Biais de verbosité*, *Cohérence*.
   - Onglet accord → valeurs ρ/κ/MAE et indulgence de la diapositive 10.
   - Onglets position et verbosité → valeurs de la diapositive 11.
   - Onglet cohérence → message d'absence de rapport, pas de plantage ; expliquer que les évaluations répétées sont la prochaine étape.
5. **Classement (Ranking) :** groq > zai > cohere avec enregistrements 8/1/7, 6/2/8 et 0/11/5 ; mentionner les deux comparaisons fusionnées incohérentes.

Arrêter le serveur avec `Ctrl+C` une fois terminé.

## 5. Clôture (diapositives 13–15)

- **Diapositive 13 — Expérience LoRA :** fine-tuning séparé dans Colab de `Qwen2.5-1.5B-Instruct` sur les données de préférence `nvidia/HelpSteer2` (8 677 entraînement / 448 validation, anglais ; entrées >3 000 tokens ignorées ; LoRA r = 16, alpha 32, dropout 0,05, projections q/k/v/o, une passe, taux d'apprentissage 1e-4, accumulation de gradients 8, Colab T4 gratuit). Baselines : 43,1 % d'accord et 42,4 % pour toujours « B ». Il n'y a pas de réponse de référence dans ce jeu de données. Sur les 448 exemples de validation, l'accord passe à 53,8 % (+10,7 points), avec des prédictions après entraînement A 78 / B 302 / égalité 68 (avant : A 77 / B 364 / égalité 7 ; étiquettes humaines : A 162 / B 190 / égalité 96). Limites : exécution unique, anglais uniquement, modèle 1,5B, non intégré au pipeline et non comparé au juge Qwen 3.8 sur les mêmes données.
- **Diapositive 14 — Limites et prochaines étapes :** échelle du pilote, évaluateur unique, indulgence/plafond, cohérence manquante, coût/latence incomplets, lacunes de preuves de sélection ; puis les six prochaines étapes, dont prolonger le résultat LoRA.
- **Diapositive 15 — Conclusion :** le projet livre un pipeline de bout en bout fonctionnel, mais le pilote valide la méthodologie plutôt qu'une fiabilité finale. Inviter aux questions.

## 6. Réponses de secours (Q&R)

- **Pourquoi seulement 8 questions ?** L'exécution enregistrée est un pilote qui valide le pipeline ; 8 questions éligibles sur 20 ont été sélectionnées avec la graine 42. Le benchmark complet compte 220 questions.
- **Pourquoi le juge semble-t-il indulgent ?** Effets plafond : pertinence et respect des consignes valent 5/5 sur chaque réponse ; score global moyen du juge 4,875 contre 4,425 pour l'humain (+0,45).
- **Comment l'accord sur l'exactitude peut-il être fort alors que l'accord global est modéré ?** L'exactitude est portée par des cas clairement justes/faux (les deux réponses erronées à q023). L'accord global est comprimé par des scores proches du maximum et un faible accord sur la complétude et la clarté.
- **Pourquoi la préférence par paires pour la réponse la plus longue est-elle réelle ?** Dans ce pilote, elle est statistiquement significative (22/31, p = 0,029), mais le test binomial traite les verdicts comme indépendants et n est petit ; à traiter comme une hypothèse pour l'exécution à plus grande échelle.
- **Pourquoi aucun chiffre de cohérence ?** Aucune évaluation répétée n'existe dans l'exécution ; la CLI s'arrête correctement et explique comment les générer. Les répétitions exigent des appels API supplémentaires et constituent une prochaine étape.
- **Pourquoi ne pas pouvoir désigner un gagnant qualité/coût ?** `cost_usd` n'est présent que pour cohere, manquant pour groq et nul pour zai ; il n'y a pas de tableau de tarifs daté. La latence est aussi une mesure unique par réponse.
- **Pourquoi les prompts du juge sont-ils en français ?** Ils ont été implémentés en français dans `src/judge/prompts.py` ; les clés JSON restent en anglais et les justifications sont demandées dans la langue de la question. C'est documenté pour la reproductibilité.
- **Que manque-t-il encore dans la justification du choix des modèles ?** Le rapport enregistre les identifiants, les paramètres et la séparation, mais les preuves de qualité avant sélection, les tarifs, licences, disponibilité et latence ne sont pas dans le dépôt et sont indiquées comme non documentées.
- **À quoi sert l'expérience LoRA ?** Elle teste si un petit juge par paires fine-tuné peut apprendre le jugement de préférence sans réponse de référence. Résultat final : 43,1 % → 53,8 % sur 448 exemples de validation (+10,7 points), au-dessus de la baseline toujours « B » à 42,4 % ; limites : exécution unique, anglais uniquement, modèle 1,5B, non intégré et non comparé au juge Qwen 3.8 sur les mêmes données.

## 7. Solutions de repli

- **Le tableau de bord ne démarre pas :** garder l'erreur du terminal, puis montrer les sections pertinentes de `docs/final/fr/rapport.md` / `rapport.docx` et les diapositives 8–11. Le rapport contient les mêmes tableaux et commandes.
- **Un fichier de rapport manque :** relancer la commande hors ligne correspondante de la section 4.1. Si `human_agreement` signale des notations manquantes, vérifier que `--human` pointe vers `human_ratings_chaimaa.json`.
- **Les fichiers d'exécution générés localement manquent :** les sorties enregistrées sont majoritairement ignorées par Git ; utiliser les tableaux du rapport et la note de fiabilité `docs/reliability/human_vs_judge_2026-12-17.md` comme repli, et restaurer le dossier d'artefacts pilotes local avant de présenter le tableau de bord en direct.
- **Pas de réseau / problème de clé API :** rien dans la démo n'appelle d'API ; ne pas tenter d'exécutions en direct des modèles ou de cohérence.
- **Peu de temps (version courte de 5 minutes) :** montrer les diapositives 1, 3, 4, 8, 10, 11, 13, 15 ; exécuter seulement `human_agreement` et les sections vue d'ensemble, fiabilité et classement du tableau de bord.
