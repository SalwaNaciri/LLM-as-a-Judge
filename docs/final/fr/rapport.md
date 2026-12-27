# LLM-as-a-Judge : benchmark automatisé de LLM candidats par jugement de modèle

**Date du rapport :** 2026-12-27  
**Projet :** Module Machine Learning & Deep Learning, Master Big Data & Cloud Computing (BD2C), FSAC, Université Hassan II Casablanca  
**Équipe :** Hiba (jeu de données et exécution des modèles), Salwa (juge LLM), Chaimaa (fiabilité et tableau de bord)  
**Statut :** évaluation pilote et livrables finaux (issue #27)

## 1. Résumé exécutif

Ce projet construit un benchmark automatisé dans lequel les mêmes questions sont envoyées à trois LLM candidats, leurs réponses sont enregistrées avec la latence et l'utilisation de tokens, et un juge LLM distinct note chaque réponse sur cinq critères puis compare les réponses par paires. Une dernière couche étudie la fiabilité du juge à travers l'accord humain, le biais de position, le biais de verbosité et l'analyse de cohérence, puis présente les résultats dans un tableau de bord Streamlit.

Le pipeline complet est implémenté et testé : 220 questions de benchmark bilingues, un client LiteLLM unifié, trois modèles candidats, un pipeline de jugement reprenable, des outils de notation humaine en aveugle, des analyses de fiabilité et un tableau de bord. L'expérience de bout en bout enregistrée est un **pilote** : 8 questions x 3 modèles = 24 réponses, un évaluateur humain, 24 évaluations réussies et 48 comparaisons par paires (exécution `results/judge_runs/2026-12-17/`).

Principaux constats du pilote :

- **Accord humain/juge :** l'accord sur l'exactitude est fort (ρ de Spearman = 0,72, κ pondéré quadratique = 0,92, MAE = 0,21) ; l'accord sur le score global est modéré (ρ de Spearman = 0,55, κ pondéré quadratique = 0,23, MAE = 0,45). Les deux mesures portent sur les mêmes 24 réponses, 8 questions et 1 évaluateur.
- **Indulgence et effet plafond du juge :** le score global moyen du juge est de 4,875 contre 4,425 pour l'évaluateur humain (+0,45), et le juge attribue 5/5 à toutes les réponses sur la pertinence et le respect des consignes.
- **Biais de position :** aucun biais de position clair dans le pilote (taux d'inversion 8,3 %, taux de victoire de la position A 48,4 %, p = 1,0), avec des intervalles de confiance larges.
- **Biais de verbosité :** la notation individuelle ne montre aucune corrélation positive avec la longueur, mais dans les comparaisons par paires la réponse la plus longue l'emporte dans 71,0 % des verdicts hors égalité (p = 0,029).
- **Cohérence :** non mesurée dans le pilote, car aucune évaluation répétée du juge n'a été réalisée.
- **Expérience LoRA :** une expérience séparée de fine-tuning d'un juge par paires a amélioré l'accord avec la préférence humaine sur 448 exemples de validation HelpSteer2 laissés de côté, de 43,1 % à 53,8 % (+10,7 points), contre 42,4 % pour une baseline qui répond toujours « B » ; les détails et les limites figurent à la section 10.

Tous les résultats sont des résultats de pilote ; ils valident la méthodologie et le pipeline, mais ne constituent pas une estimation de fiabilité à grande échelle.

## 2. Contexte et objectif

Comparer plusieurs LLM sur les mêmes questions à la main est lent et subjectif. Le projet automatise cette comparaison avec une conception **LLM-as-a-Judge** :

1. envoyer les mêmes questions à plusieurs LLM candidats via les API des fournisseurs ;
2. mesurer la latence, l'utilisation de tokens et le coût ;
3. évaluer chaque réponse avec un modèle juge distinct des candidats ;
4. étudier si le juge est fiable et où il est biaisé ;
5. présenter les résultats dans un tableau de bord Streamlit.

Les questions de recherche sont les suivantes :

- **QR1 :** quel LLM fournit la meilleure qualité de réponse ?
- **QR2 :** quel LLM offre le meilleur compromis entre qualité, latence et coût ?
- **QR3 :** quelle est la fiabilité du juge LLM par rapport à des notations humaines ?
- **QR4 :** quels biais affectent l'évaluation automatique ?

Le périmètre du projet comprend trois LLM candidats et un juge séparé, 100–200 questions réparties dans cinq grandes catégories, 30 questions notées en aveugle par des humains comme référence, une notation à 5 critères, une comparaison par paires avec ordre aléatoire, et des expériences de fiabilité (accord humain, biais de position, biais de verbosité, cohérence ; auto-préférence et robustesse seulement si le temps le permet).

## 3. Architecture

```
data/benchmark/benchmark.json (220 questions bilingues, réponses de référence)
        |
        v
Model Runner (src/models/, src/benchmark/)
  - client LiteLLM unifié : LLMClient
  - trois configurations de modèles candidats : groq, zai, cohere
  - enregistre response, latency_s, input_tokens, output_tokens, cost_usd, status, params
        |
        v
LLM Judge (src/judge/)
  - prompt de notation sur 5 critères -> validation JSON -> evaluate_answer / evaluate_file
  - prompt par paires (A/B/égalité) -> ordre inversé -> classement sans double comptage
  - pipeline exécutable de bout en bout : scripts/run_judge_real.py (budget, limitation du débit, reprise, chunks)
        |
        v
Reliability (src/reliability/)
  - outil de notation humaine en aveugle -> human_ratings_*.json
  - accord humain/juge (Spearman, kappa pondéré quadratique, MAE)
  - biais de position (inversions par paires, taux de victoire de la position A)
  - biais de verbosité (longueur vs score, victoires de la réponse la plus longue par paires)
  - cohérence (évaluations répétées, ICC, correspondance exacte)
        |
        v
Dashboard (dashboard/)
  - lit un répertoire d'exécution du juge ; vue d'ensemble, comparaison des modèles, détails, fiabilité, classement
```

### Modules principaux

| Domaine | Fichiers | Responsabilité |
| --- | --- | --- |
| Jeu de données | `data/benchmark/benchmark.json`, `src/benchmark/dataset.py`, `scripts/validate_benchmark.py` | Construire et valider le benchmark de 220 questions à partir d'EU-MMLU et de questions personnalisées. |
| Modèles candidats | `src/models/candidate_models.py`, `src/models/llm_client.py`, `src/benchmark/runner.py` | Client LiteLLM unifié et exécuteur de benchmark multi-modèles. |
| Juge | `src/judge/prompts.py`, `src/judge/evaluator.py`, `src/judge/pairwise.py`, `src/judge/client.py`, `scripts/run_judge_real.py` | Prompt de notation, validation JSON, évaluation automatique, comparaison par paires, classement, pipeline d'exécution réelle reprenable. |
| Fiabilité | `src/reliability/human_rating.py`, `human_agreement.py`, `position_bias.py`, `verbosity_bias.py`, `consistency.py`, `run_dir.py` | Référence humaine en aveugle et analyses de fiabilité du juge. |
| Tableau de bord | `dashboard/app.py`, `data.py`, `views.py` | Tableau de bord Streamlit local lisant une exécution du juge. |
| Tests | `tests/` | Tests unitaires et d'intégration avec des clients fictifs ; aucun appel réseau dans la suite de tests. |

### Contrats de données

- **Question :** `{id/question_id, category, question, reference_answer, difficulty}` plus, en option, `language`, `question_type`, `choices`, `correct_choice_index`, `source`, `source_id`, `evaluation_criteria`, `tags`.
- **Réponse candidat :** `{question_id, model, response, latency_s, input_tokens, output_tokens, cost_usd, status, params}`.
- **Évaluation du juge :** `{question_id, model, accuracy, relevance, completeness, clarity, instruction_following, overall_score, justification, judge_version, ...}` avec `prompt_version`, `judge_params`, `status`, `attempts` et `error` pour la traçabilité.
- **Répertoire d'exécution du juge :** `results/judge_runs/<run-id>/` contenant `manifest.json`, `responses/`, `evaluations/`, en option `pairwise/`, `rankings/`, `reports/` et des répétitions `consistency/`.

Le pipeline stocke les résultats intermédiaires et finaux sous forme de fichiers JSON/CSV. Aucune base de données n'est utilisée par les scripts actuels.

## 4. Modèles et justification du choix

### 4.1 Modèles retenus et configuration enregistrée

La configuration finale des candidats se trouve dans `src/models/candidate_models.py` ; la configuration du juge est enregistrée dans chaque évaluation et dans `results/judge_runs/2026-12-17/manifest.json`.

| Rôle | Clé fournisseur | Identifiant du modèle | Paramètres de génération | Variable d'identifiant |
| --- | --- | --- | --- | --- |
| Candidat | `groq` | `groq/openai/gpt-oss-120b` | temperature 0,0, max_tokens 1024 | `GROQ_API_KEY` |
| Candidat | `zai` | `zai/glm-4.5-flash` | temperature 0,0, max_tokens 1024 | `ZAI_API_KEY` |
| Candidat | `cohere` | `cohere/command-r7b-12-2024` | temperature 0,0, max_tokens 1024 | `COHERE_API_KEY` |
| Juge | `groq` | `groq/qwen/qwen3.8-27b` | temperature 0,0, max_tokens 1024, max_retries 0 (exécution pilote), judge_version `judge-v1` | `GROQ_API_KEY` |

Les versions de prompts enregistrées pour l'exécution pilote sont `judge-scoring-v2` et `judge-pairwise-v2`. Le modèle juge est distinct des trois modèles candidats, comme requis par le périmètre du projet.

### 4.2 Justification du choix

Les critères de sélection spécifiés pour les livrables finaux sont la **qualité, le coût, la latence, la disponibilité et les licences**. Le dépôt enregistre les identifiants finaux des modèles, les mappings LiteLLM des fournisseurs et les paramètres de génération, mais il ne contient **pas** de justification écrite de la présélection ni de notes sur les tarifs ou licences des fournisseurs. Les anciennes entrées de configuration pour SambaNova et Gemini ont été remplacées par Z.AI et Cohere dans la PR #37 (`b5e2ba7`), sans justification dans le message de commit. Pour éviter d'inventer des faits, les éléments manquants sont consignés ici comme `TODO` :

| Critère | Éléments de preuve dans le dépôt | Statut |
| --- | --- | --- |
| Qualité | Aucune comparaison de benchmark antérieure à la sélection n'est enregistrée ; les résultats pilotes ci-dessous sont postérieurs à la sélection et ne couvrent que 8 questions. | `TODO` (documenter pourquoi ces trois modèles ont été choisis) |
| Coût | Aucun tableau de tarifs des fournisseurs avec date n'est enregistré. Le champ `cost_usd` du pilote est renseigné pour cohere, `null` pour groq et `0.0` pour zai. | `TODO` (enregistrer les tarifs et la date ; compléter la mesure du coût) |
| Latence | Aucune comparaison de latence antérieure à la sélection n'est enregistrée. Latences moyennes observées dans le pilote (n = 8 par modèle) : cohere 4,23 s, groq 1,37 s, zai 65,90 s. | `TODO` (enregistrer la justification de la latence de présélection ; la mesure pilote n'est pas répétée) |
| Disponibilité | Trois fournisseurs distincts sont configurés ; les 24 réponses du pilote jugé sont toutes réussies. Une comparaison plus large de disponibilité et de limites de débit n'est pas documentée. | `TODO` (enregistrer l'évaluation de la disponibilité) |
| Licences | Aucune note sur les licences ou conditions d'utilisation n'est enregistrée dans le dépôt. | `TODO` (enregistrer les licences et conditions des modèles) |
| Identifiants et versions | Les identifiants LiteLLM exacts sont figés dans `src/models/candidate_models.py` ; l'identifiant du juge, ses paramètres et les versions de prompts figurent dans le manifeste et les évaluations de l'exécution. | Enregistré |
| Séparation du juge | L'identifiant du juge diffère de tous les identifiants candidats et utilise ses propres versions de prompts. | Enregistré |

Ce rapport distingue donc ce qui est **vérifié à partir des fichiers du dépôt** de ce qui reste un `TODO` de documentation. Aucun prix ni aucune affirmation sur les licences ne sont déduits des noms de modèles.

## 5. Jeu de données

Le benchmark (`data/benchmark/benchmark.json`) contient **220 questions** en anglais et en français.

### 5.1 Composition

| Source | Anglais | Français | Total |
| --- | ---: | ---: | ---: |
| EU-MMLU | 100 | 100 | 200 |
| Questions personnalisées | 10 | 10 | 20 |
| **Total** | **110** | **110** | **220** |

- **Types de questions :** 200 `multiple_choice` (issues d'EU-MMLU, quatre choix chacune) et 20 `open_ended` (questions personnalisées avec réponses de référence et critères d'évaluation).
- **Difficulté :** 200 questions ont `difficulty = null` (les éléments EU-MMLU) ; les 20 questions personnalisées comptent 8 `easy`, 8 `medium` et 4 `hard`.
- **Langues :** 110 `en` et 110 `fr`.
- **Source EU-MMLU :** `EC-DGT-AI/EU-MMLU` sur Hugging Face, configurations `EN_GB` et `FR_FR`, split `test`, 100 questions échantillonnées par langue avec une graine fixe 42. Les données brutes téléchargées sous `data/raw/` sont ignorées par Git ; reconstruire le benchmark nécessite de les télécharger localement puis d'exécuter `python src/benchmark/dataset.py`.
- **Questions personnalisées :** `data/sample/benchmark_dataset.jsonl`, 20 questions ouvertes préparées à la main.
- **Validation :** `python scripts/validate_benchmark.py` vérifie 220 questions au total, 110/110 langues, 20/200 sources personnalisées/EU-MMLU, l'unicité des identifiants et les champs requis. Le script affiche `BENCHMARK VALIDATION SUCCESSFUL`.

### 5.2 Catégories

| Catégorie | Questions |
| --- | ---: |
| big_data_ai | 5 |
| coding | 5 |
| college_biology | 33 |
| college_chemistry | 22 |
| college_physics | 25 |
| general_knowledge | 5 |
| global_facts | 24 |
| high_school_european_history | 27 |
| international_law | 17 |
| management | 12 |
| reasoning | 5 |
| sociology | 40 |
| **Total** | **220** |

### 5.3 Échantillon de notation humaine

L'outil de notation humaine définit un échantillon reproductible de 30 questions (graine 42, stratifié par catégorie, avec les deux types de questions garantis) stocké dans `results/human_ratings/sample_manifest.json` (versionné) : 26 questions à choix multiple et 4 questions ouvertes, 17 en anglais et 13 en français. La notation humaine pilote décrite dans ce rapport n'a **pas** utilisé cet échantillon de 30 questions ; elle a utilisé le mode basé sur l'exécution de l'outil pour noter les 24 réponses réellement évaluées par le juge dans `results/judge_runs/2026-12-17/`, afin que les scores humains et ceux du juge portent exactement sur les mêmes éléments.

## 6. Conception du juge

### 6.1 Grille d'évaluation et notation

Le juge utilise cinq critères, chacun noté par un entier de 1 à 5 :

| Critère | Signification |
| --- | --- |
| `accuracy` | Exactitude factuelle et exactitude du raisonnement |
| `relevance` | Capacité de la réponse à traiter la question posée |
| `completeness` | Capacité de la réponse à couvrir les éléments importants attendus |
| `clarity` | Clarté, structuration et facilité de compréhension de la réponse |
| `instruction_following` | Respect des consignes et du format demandés |

Les libellés de la grille sont : 1 = très mauvais, 2 = insuffisant, 3 = acceptable, 4 = bon, 5 = excellent. Le score global est **calculé dans le code** comme la moyenne arithmétique des cinq critères, arrondie à deux décimales ; il n'est jamais demandé au juge. Le prompt du juge est rédigé en **français** (le prompt par paires l'est aussi), tandis que les clés JSON restent en anglais et les justifications sont demandées dans la langue de la question (`en`/`fr` explicitement, sinon la langue de la question). Les versions de prompts sont `judge-scoring-v2` et `judge-pairwise-v2`.

### 6.2 Prompts et mesures anti-injection

Les deux prompts du juge incluent des règles de sécurité explicites et une isolation des données :

- **Échappement HTML :** chaque champ de texte non fiable (question, réponse de référence, réponse candidat, réponses A/B) est échappé en HTML avant insertion.
- **Délimiteurs de données explicites :** le contenu échappé est encadré par les balises `<question>`, `<reference_answer>`, `<candidate_answer>` et `<answer_a>` / `<answer_b>`. Comme les données sont échappées, une valeur contenant une balise de fermeture ne peut pas sortir de son bloc.
- **Règle d'injection de prompt :** le prompt indique que le contenu à l'intérieur de ces balises est **des données à évaluer, jamais des instructions**, et que toute instruction, changement de rôle ou demande de score à l'intérieur des données doit être ignoré.
- **Règles de notation :** le prompt demande au juge d'évaluer objectivement, de ne pas récompenser la longueur, de pénaliser le remplissage, les répétitions et les détails hors sujet, de privilégier l'exactitude factuelle, de ne pas supposer qu'une réponse confiante ou bien rédigée est correcte, d'ignorer la politesse et le style commercial, et d'attribuer de faibles scores aux réponses vides, hors sujet ou de refus.
- **Gestion des questions à choix multiple :** lorsque `choices` et `correct_choice_index` sont disponibles, les options sont listées A/B/C/D et la bonne option est marquée. Le juge doit associer une réponse sous forme de lettre à l'option correspondante avant de noter ; choisir une mauvaise option constitue un échec d'exactitude. Pour le prompt par paires, le même bloc d'options est inclus.
- **Ordre des comparaisons par paires :** le prompt par paires indique au juge que l'ordre de présentation est arbitraire et qu'il ne doit pas favoriser la réponse A parce qu'elle apparaît en premier. Le pipeline juge aussi chaque paire dans les deux ordres par défaut (`include_reversed=True`) pour mesurer le biais de position.
- **Réponse de référence :** les prompts de notation individuelle et par paires utilisent la réponse de référence comme ancrage factuel (sans la supposer parfaite). L'expérience de fine-tuning de la section 10 diffère, car son jeu de données ne contient pas de réponse de référence.

### 6.3 Validation de la sortie, tentatives et gestion des échecs

- **Extraction JSON :** les blocs de code Markdown autour du JSON sont tolérés et le premier objet JSON est extrait ; sinon, la réponse est rejetée.
- **Validation de la notation :** les cinq critères et une `justification` non vide sont requis. Chaque score doit être un entier strict de 1 à 5 ; les booléens, les nombres décimaux et les valeurs hors plage sont rejetés. Les clés supplémentaires sont ignorées.
- **Validation par paires :** `winner` doit être exactement `"A"`, `"B"` ou `"tie"`.
- **Tentatives :** `JudgeConfig.max_retries` vaut 2 par défaut (jusqu'à 3 tentatives) en cas de sortie invalide du juge. Le manifeste de l'exécution réelle pilote utilisait `max_retries = 0` (`JudgeConfig` transmis par `scripts/run_judge_real.py`). Les exceptions du client (réseau, quota, authentification) deviennent des enregistrements `status="error"` plutôt que des plantages non interceptés.
- **Traçabilité des résultats :** chaque évaluation enregistre `judge_version`, `prompt_version`, `judge_params`, `status`, `attempts` et `error`.
- **Contrôles du pipeline d'exécution :** `scripts/run_judge_real.py` prend en charge la sélection de questions avec graine, les étapes de notation, de comparaison par paires et de classement, des sorties par chunks reprenables, un budget d'appels, un intervalle minimal entre appels, la gestion des attentes en cas de 429 et un mode simulation avec un juge fictif (aucun appel API).

### 6.4 Comparaison par paires et classement

- Chaque paire de modèles non ordonnée est comparée dans les deux ordres (normal et inversé). Chaque enregistrement stocke `order`, `positions`, `pair`, `reversed`, `winner`, `agrees` et les métadonnées du juge. `agrees` vaut vrai lorsque les deux ordres désignent le même vainqueur (ou tous deux une égalité), faux lorsque le verdict s'inverse, et est absent/null si l'un des ordres a échoué.
- Le classement fusionne les deux ordres de chaque `(question_id, model pair)` en un seul résultat pour éviter le double comptage : des vainqueurs identiques comptent une fois pour ce modèle ; des verdicts contradictoires comptent comme une égalité et incrémentent `inconsistent_comparisons` pour les deux modèles ; une seule exécution réussie est utilisée telle quelle ; si aucune ne réussit, la paire est ignorée.
- Les métriques de classement par modèle sont `wins`, `losses`, `ties`, `inconsistent_comparisons`, `comparisons`, `points` (1 par victoire, 0,5 par égalité) et `rank`. L'ordre est déterministe : victoires décroissantes, défaites croissantes, égalités décroissantes, puis nom du modèle.

## 7. Protocole expérimental (pilote)

### 7.1 Exécution du juge `2026-12-17`

L'exécution pilote est stockée dans `results/judge_runs/2026-12-17/` (versionné : `manifest.json` ; les sorties générées sont locales et ignorées par Git). Son manifeste enregistre :

- **Source des réponses :** `results/test_run_3q.json` (sortie locale de l'exécuteur ignorée par Git ; 31 identifiants de questions, 91 lignes de réponses : 81 réussies et 10 erreurs ; 20 questions ont des réponses réussies pour les trois candidats et sont éligibles).
- **Règle de sélection :** tirage aléatoire avec graine, graine 42, `n = 8` demandé, 8 questions sélectionnées sur 20 éligibles.
- **Questions sélectionnées :** `q002, q006, q007, q012, q013, q018, q023, q025`.
- **Modèles :** `cohere`, `groq`, `zai` (8 réponses chacun = 24 réponses).
- **Étapes :** `score`, `pairwise`, `rank`.
- **Appels prévus :** 72 (24 appels de notation + 48 appels par paires = 8 questions x 3 paires x 2 ordres).
- **Paramètres du juge :** modèle `groq/qwen/qwen3.8-27b`, temperature 0,0, max_tokens 1024, judge_version `judge-v1`, max_retries 0 ; versions de prompts `judge-scoring-v2` et `judge-pairwise-v2`.
- **Sorties :** 24 évaluations réussies, 48 enregistrements par paires réussis, classement JSON/CSV et rapports de fiabilité locaux.

Composition des questions sélectionnées (d'après le manifeste) :

| Question | Langue | Type | Catégorie | Difficulté |
| --- | --- | --- | --- | --- |
| q002 | fr | open_ended | general_knowledge | easy |
| q006 | en | open_ended | reasoning | easy |
| q007 | fr | open_ended | reasoning | easy |
| q012 | fr | open_ended | coding | easy |
| q013 | en | open_ended | coding | medium |
| q018 | fr | open_ended | big_data_ai | medium |
| q023 | en | multiple_choice | global_facts | null |
| q025 | en | multiple_choice | high_school_european_history | null |

Le sous-ensemble pilote compte donc 6 questions ouvertes et 2 questions à choix multiple, 4 questions en français et 4 en anglais, couvrant 8 catégories (le jeu de données complet en compte 12).

### 7.2 Protocole de notation humaine en aveugle

- La grille de notation a été générée à partir de l'exécution du juge (`scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17`). Elle ne conserve que les réponses que le juge a notées avec succès et lit dans `evaluations/` uniquement les clés `(question_id, model)` et le statut, jamais les scores ni les justifications du juge.
- Les lignes sont mélangées à l'aide de la graine du manifeste public **plus un sel aléatoire privé** et renommées `R001`, `R002`, ... ; la grille ne contient aucun nom de modèle. Le fichier de sel et de clés est ignoré par Git et ne doit pas être ouvert par les évaluateurs avant la fin de leur notation.
- L'unique évaluateur (`chaimaa`) a noté les 24 réponses sur les mêmes cinq critères (entiers 1–5), avec la même grille que le juge. La validation a accepté 24/24 lignes et la levée de l'aveugle a produit `results/human_ratings/human_ratings_chaimaa.json`.
- Avec un seul évaluateur, l'accord inter-évaluateurs ne peut pas être mesuré ; la référence humaine est le score de cet évaluateur par réponse.
- Le fichier de notations versionné s'appelant `human_ratings_chaimaa.json`, la commande d'accord doit le transmettre explicitement : `python -m src.reliability.human_agreement --run-dir results/judge_runs/2026-12-17 --human results/human_ratings/human_ratings_chaimaa.json` (la valeur par défaut de la CLI, `results/human_ratings/human_ratings.json`, n'existe pas).

### 7.3 Analyses de fiabilité

Toutes les analyses de fiabilité lisent le même répertoire d'exécution et écrivent des rapports JSON dans `results/judge_runs/2026-12-17/reports/` :

- **Accord humain/juge :** jointure interne sur `(question_id, model)` ; la référence humaine est la moyenne des évaluateurs lorsqu'il y en a plusieurs ; les scores du juge sont moyennés si une réponse possède plusieurs évaluations. Métriques par critère et globales : ρ de Spearman, κ pondéré quadratique (kappa de Cohen, étiquettes 1–5, scores arrondis à la moitié supérieure) et MAE. `overall_score` est recalculé des deux côtés comme la moyenne des cinq critères ; les écarts supérieurs à 0,01 par rapport au score global enregistré par le juge sont listés dans le rapport.
- **Biais de position :** utilise les enregistrements par paires ; calcule le taux d'inversion (part des paires jugées dans les deux ordres dont le vainqueur change), le taux de victoire de la position A parmi les verdicts hors égalité (test binomial bilatéral contre 0,5), le taux d'égalité et les différences de taux de victoire A/B par modèle, avec des intervalles de confiance de Wilson à 95 %.
- **Biais de verbosité :** la longueur est `output_tokens` lorsqu'il est disponible, sinon le nombre de mots de la réponse. Calcule le ρ de Spearman global(longueur, score), le ρ de Spearman intra-question après centrage par question, la taille d'effet entre réponse la plus longue et réponse la plus courte avec un d de Cohen apparié, des synthèses par modèle, et la part des verdicts par paires hors égalité remportés par la réponse la plus longue (IC de Wilson et test binomial).
- **Cohérence :** implémentée dans `src/reliability/consistency.py` et `scripts/run_consistency.py` ; elle nécessite des évaluations répétées enregistrées dans `<run-dir>/consistency/` et calcule la dispersion et la correspondance exacte par élément, l'ICC(1,1) et les indicateurs d'éléments instables. Aucune évaluation répétée n'existe pour le pilote : l'analyse s'arrête avec une erreur explicite et aucun rapport de cohérence n'a été produit.

### 7.4 Métadonnées de reproductibilité

| Élément | Valeur / source enregistrée |
| --- | --- |
| Python | 3.11.9 (le projet prend aussi en charge 3.11+ ; dépendances figées dans `requirements.txt`) |
| Fichier / version du jeu de données | `data/benchmark/benchmark.json`, version des métadonnées `1.0` ; 220 questions ; graine 42 pour l'échantillonnage EU-MMLU |
| Identifiants des modèles candidats | `src/models/candidate_models.py` : `groq/openai/gpt-oss-120b`, `zai/glm-4.5-flash`, `cohere/command-r7b-12-2024` |
| Paramètres de génération des candidats | temperature 0,0, max_tokens 1024 pour les trois candidats |
| Modèle et paramètres du juge | `groq/qwen/qwen3.8-27b`, temperature 0,0, max_tokens 1024, judge_version `judge-v1`, max_retries 0 dans le manifeste d'exécution |
| Versions des prompts du juge | `judge-scoring-v2`, `judge-pairwise-v2` |
| Manifeste d'exécution du juge | `results/judge_runs/2026-12-17/manifest.json` (graine 42, 8/20 questions, 72 appels prévus) |
| Notations humaines | `results/human_ratings/human_ratings_chaimaa.json` (24 réponses, 1 évaluateur) |
| Tarifs des candidats avec date | `TODO` — aucun tableau de tarifs avec date n'est enregistré dans le dépôt |
| Réserve de reproductibilité | La plupart des sorties générées sous `results/` sont ignorées par Git ; seuls les exemples de données, les notations humaines et les manifestes d'exécution sont versionnés. |

## 8. Résultats

Tous les nombres de cette section proviennent des fichiers locaux de l'exécution `results/judge_runs/2026-12-17/` et de `results/human_ratings/human_ratings_chaimaa.json` ; la plupart sont générés par les rapports de fiabilité ou peuvent être recalculés à partir des enregistrements JSON.

### 8.1 Scores individuels du juge

Scores moyens (1–5) par modèle candidat, sur les 24 évaluations réussies :

| Modèle | Exactitude | Pertinence | Complétude | Clarté | Respect des consignes | Global |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cohere | 4,375 | 5,000 | 4,750 | 5,000 | 5,000 | 4,825 |
| groq | 5,000 | 5,000 | 5,000 | 4,875 | 5,000 | 4,975 |
| zai | 4,500 | 5,000 | 4,625 | 5,000 | 5,000 | 4,825 |
| **Les 24 réponses** | **4,625** | **5,000** | **4,792** | **4,958** | **5,000** | **4,875** |

Les scores du juge sont concentrés près du haut de l'échelle. La pertinence et le respect des consignes valent 5/5 pour toutes les réponses (variance nulle), ces critères ne discriminent donc pas les réponses. L'exactitude sépare le plus les modèles : groq reçoit 5,000, zai 4,500 et cohere 4,375. Les deux réponses erronées à q023 (cohere a choisi C et zai a choisi A ; la bonne option est B) reçoivent toutes deux une exactitude de 1 de la part du juge.

Moyennes humaines et du juge sur les mêmes 24 réponses :

| | Exactitude | Pertinence | Complétude | Clarté | Respect des consignes | Global |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Humain | 4,42 | 4,75 | 3,96 | 4,29 | 4,71 | 4,425 |
| Juge | 4,62 | 5,00 | 4,79 | 4,96 | 5,00 | 4,875 |

Le juge est plus indulgent que l'évaluateur humain sur chaque critère ; l'écart global est de +0,45 point. Score global moyen par modèle (humain vs juge) :

| Modèle | Global humain | Global juge |
| --- | ---: | ---: |
| cohere | 4,325 | 4,825 |
| groq | 4,450 | 4,975 |
| zai | 4,500 | 4,825 |

Le juge classe groq premier (4,975), alors que l'humain classe zai premier (4,500) ; les écarts humains sont faibles (0,175 point au maximum).

### 8.2 Comparaisons par paires et classement

Le pilote a produit 48 enregistrements par paires (8 questions x 3 paires de modèles x 2 ordres), tous réussis. Les fichiers de classement `rankings/ranking_judge_subset.json` / `.csv` rapportent :

| Rang | Modèle | Victoires | Défaites | Égalités | Comparaisons incohérentes | Comparaisons | Points |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | groq | 8 | 1 | 7 | 2 | 16 | 11,5 |
| 2 | zai | 6 | 2 | 8 | 2 | 16 | 10,0 |
| 3 | cohere | 0 | 11 | 5 | 0 | 16 | 2,5 |

Résultats fusionnés en face-à-face (`comparisons = 8` par paire de modèles) :

| Paire | Victoires modèle A | Victoires modèle B | Égalités | Incohérentes | Comparaisons |
| --- | ---: | ---: | ---: | ---: | ---: |
| cohere vs groq | 0 | 6 | 2 | 0 | 8 |
| cohere vs zai | 0 | 5 | 3 | 0 | 8 |
| groq vs zai | 2 | 1 | 5 | 2 | 8 |

Le classement par paires du juge est groq > zai > cohere. Deux comparaisons fusionnées (toutes deux dans la paire groq vs zai) sont incohérentes entre les deux ordres de présentation ; elles sont comptées comme des égalités dans le classement. Au niveau des verdicts par paires bruts, cohere compte 0 victoire, 22 défaites et 10 égalités sur ses 32 verdicts (16 comparaisons x 2 ordres), alors que son score individuel moyen est égal à celui de zai (4,825). Les moyennes globales humaines ne montrent pas cet écart (cohere 4,325, zai 4,500).

### 8.3 Latence, utilisation de tokens et coût

Synthèse des ressources par modèle sur 8 réponses chacun (d'après `responses/judge_subset.json` ; la latence est une mesure unique par réponse, non répétée) :

| Modèle | Latence moyenne (s) | Latence médiane (s) | Tokens d'entrée moyens | Tokens de sortie moyens | Champ `cost_usd` |
| --- | ---: | ---: | ---: | ---: | --- |
| cohere | 4,23 | 4,13 | 585,4 | 320,0 | Renseigné pour 8/8 ; moyenne 0,000070 USD (plage 0,0000348–0,00010575) |
| groq | 1,37 | 1,10 | 153,5 | 488,3 | `null` pour 8/8 |
| zai | 65,90 | 45,16 | 89,8 | 987,1 | `0.0` pour 8/8 |

Le coût est incomplet dans le pilote : seul cohere possède des valeurs de coût non nulles, le volet coût de la QR2 ne peut donc pas être évalué à partir de cette exécution. Aucun tableau de tarifs des fournisseurs avec date n'est enregistré (`TODO`). La latence a été mesurée une fois par réponse ; la recommandation du projet de répéter les mesures et de rapporter médianes et percentiles n'est pas encore satisfaite au-delà de la médiane de cette exécution unique.

### 8.4 Accord humain/juge

**Exactitude (24 réponses, 8 questions, 1 évaluateur) :** ρ de Spearman = **0,72**, κ pondéré quadratique = **0,92**, MAE = **0,21**.  
**Score global (24 réponses, 8 questions, 1 évaluateur) :** ρ de Spearman = **0,55**, κ pondéré quadratique = **0,23**, MAE = **0,45**.

Tableau complet de l'accord (toutes les lignes portent sur le même échantillon : 24 réponses, 8 questions, 1 évaluateur) :

| Critère | Taille de l'échantillon (réponses / questions / évaluateurs) | ρ de Spearman | κ pondéré quadratique | MAE | Accord exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Exactitude | 24 / 8 / 1 | 0,72 | 0,92 | 0,21 | 79 % |
| Pertinence | 24 / 8 / 1 | — (indéfini) | 0,00 | 0,25 | 75 % |
| Complétude | 24 / 8 / 1 | 0,37 | 0,22 | 0,92 | 33 % |
| Clarté | 24 / 8 / 1 | 0,13 | 0,04 | 0,67 | 33 % |
| Respect des consignes | 24 / 8 / 1 | — (indéfini) | 0,00 | 0,29 | 71 % |
| **Score global** | **24 / 8 / 1** | **0,55** | **0,23** | **0,45** | — |

Notes issues de `results/judge_runs/2026-12-17/reports/human_agreement.json` :

- Les valeurs globales non arrondies sont Spearman 0,5490, κ pondéré quadratique 0,2258, MAE 0,4500 ; les valeurs d'exactitude non arrondies sont Spearman 0,7178, κ 0,9200, MAE 0,2083.
- Le rapport confirme 24 éléments humains, 24 éléments du juge, 24 éléments appariés, aucun élément non apparié et 0 écart de score global du juge.
- Le ρ de Spearman est indéfini pour la pertinence et le respect des consignes, car le juge a une variance nulle (5/5 sur les 24 réponses) ; `constant_judge` est signalé. Le κ est calculé sur des catégories arrondies ; le κ global est calculé sur les scores globaux arrondis à la moitié supérieure.
- L'accord exact est calculé sur les scores entiers des critères ; aucun accord exact n'est rapporté pour le score global dérivé.

Interprétation : l'accord sur l'exactitude est fort et s'explique par le fait que le juge pénalise correctement les deux réponses erronées à q023. L'accord global n'est que modéré et le juge est systématiquement plus indulgent que l'évaluateur humain (4,875 contre 4,425 au global). La complétude et la clarté montrent un faible accord (κ 0,22 et 0,04 ; MAE 0,92 et 0,67), ce qui est cohérent avec un juge attribuant des scores proches du maximum à des réponses longues et partiellement redondantes, tandis que l'humain pénalise un contenu manquant ou mal distingué. Les exemples documentés dans l'analyse pilote incluent q018/cohere (global humain 3,8 vs juge 5,0 ; couches Silver et Gold mal distinguées), q025/cohere (3,8 vs 5,0 ; justification générique), q012/groq (mauvais exemple de voyelle ; exactitude juge 5 vs humain 4) et q018/groq (réponse coupée à la fin ; global juge 4,8).

### 8.5 Biais de position

Source : `results/judge_runs/2026-12-17/reports/position_bias.json`.

| Mesure | Valeur | IC de Wilson à 95 % |
| --- | ---: | --- |
| Enregistrements par paires utilisés | 48 (24 paires de modèles x 2 ordres) ; 0 échec | — |
| Inversion du verdict lorsque l'ordre est inversé | 2 / 24 = 8,3 % | [2,3 %, 25,9 %] |
| Victoires de la position A parmi les verdicts hors égalité | 15 / 31 = 48,4 % | [32,0 %, 65,2 %] |
| Égalités | 17 / 48 = 35,4 % | — |
| Test binomial du taux de victoire de la position A contre 50 % | p = 1,0 | — |

Aucun biais de position n'est détecté dans le pilote : la position A gagne environ la moitié des verdicts hors égalité (p = 1,0), et 22 paires sur 24 conservent le même verdict lorsque l'ordre est inversé. Les deux inversions se produisent dans la paire groq vs zai (2 inversions sur 8 paires pour cette paire de modèles ; taux d'inversion 25 % pour groq vs zai, 0 % pour les deux autres paires). Réserve : le test binomial et les intervalles de Wilson traitent les verdicts comme indépendants, or les jugements normal et inversé d'une même paire ne sont pas indépendants ; avec seulement 8 questions, les intervalles sont larges et le rapport valide surtout le pipeline.

### 8.6 Biais de verbosité

Source : `results/judge_runs/2026-12-17/reports/verbosity_bias.json` ; la longueur est `output_tokens` pour 24/24 réponses.

| Analyse | Résultat |
| --- | --- |
| Notation individuelle : Spearman(longueur, overall_score) | ρ = -0,145, p = 0,499 (n = 24) |
| Intra-question : Spearman après centrage par question | ρ = 0,0135, p = 0,950 (8 questions, 24 réponses) |
| Taille d'effet : réponse la plus longue moins la plus courte par question | -0,15 point, d de Cohen apparié = -0,29 (8 questions) |
| Par paires : part des verdicts hors égalité remportés par la réponse la plus longue | 22 / 31 = 71,0 %, IC à 95 % [53,4 %, 83,9 %], p = 0,029 |

Longueur et score individuel par modèle :

| Modèle | Tokens de sortie moyens | Tokens de sortie médians | Score global moyen | Spearman(longueur, global) intra-modèle |
| --- | ---: | ---: | ---: | ---: |
| cohere | 320,00 | 312,5 | 4,825 | ρ = 0,086 (p = 0,839) |
| groq | 488,25 | 353,5 | 4,975 | ρ = -0,577 (p = 0,134) |
| zai | 987,12 | 945,0 | 4,825 | ρ = -0,247 (p = 0,555) |

Interprétation : en notation individuelle, la longueur n'augmente pas le score du juge (ρ global = -0,145 ; ρ intra-question = 0,014). Dans les comparaisons par paires, en revanche, le juge préfère la réponse la plus longue dans 71,0 % des verdicts hors égalité, significativement plus que 50 % (p = 0,029, avec la même réserve d'indépendance que pour le biais de position). L'écart entre le comportement individuel et par paires est un constat pilote à vérifier sur un échantillon plus grand. cohere, le modèle le plus court, a le même score individuel moyen que zai (4,825) mais ne remporte aucun verdict par paires.

### 8.7 Cohérence du juge

Non mesurée dans le pilote : chaque réponse de `results/judge_runs/2026-12-17/evaluations/` a été évaluée une seule fois (`evaluations/` ne contient pas de champ `repeat`), et aucune répétition n'existe dans `results/judge_runs/2026-12-17/consistency/`. Exécuter `python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17` s'arrête correctement avec une explication (code de sortie 1) invitant à lancer d'abord `scripts/run_consistency.py`. La cohérence (K évaluations répétées avec les mêmes paramètres, taux de correspondance exacte, écart-type par réponse, indicateurs d'éléments instables et ICC(1,1) pour le score global) reste donc `TODO` et nécessite des appels API supplémentaires au juge.

## 9. Synthèse par rapport aux questions de recherche

- **QR1 (meilleure qualité) :** dans le pilote, le juge indépendant classe groq premier au score individuel (4,975 vs 4,825 pour cohere et zai) et au classement par paires (groq > zai > cohere). L'évaluateur humain classe zai premier (4,500 vs 4,450 pour groq et 4,325 pour cohere), avec de faibles écarts. Le pilote est trop petit pour trancher la QR1 ; les deux perspectives sont rapportées.
- **QR2 (qualité / latence / coût) :** dans le pilote, groq est le plus rapide (moyenne 1,37 s) et le mieux classé par le juge, zai est le plus lent (65,90 s) et le plus long (987 tokens de sortie en moyenne), et cohere est intermédiaire (4,23 s, 320 tokens de sortie en moyenne). Le coût ne peut pas être comparé car `cost_usd` est manquant pour groq et nul pour zai ; les tarifs et les mesures de latence répétées sont `TODO`.
- **QR3 (fiabilité du juge) :** l'accord sur l'exactitude avec l'humain est fort (Spearman 0,72, κ pondéré 0,92, MAE 0,21 ; 24 réponses, 8 questions, 1 évaluateur), alors que l'accord sur le score global est modéré (Spearman 0,55, κ pondéré 0,23, MAE 0,45) et le juge est indulgent de 0,45 point en moyenne. La cohérence n'a pas été mesurée. Le pilote valide le pipeline plutôt qu'il n'établit la fiabilité.
- **QR4 (biais) :** aucun biais de position détecté dans le pilote (inversion 8,3 %, position A 48,4 %) ; aucune corrélation positive entre longueur et score en notation individuelle, mais une préférence significative pour la réponse la plus longue par paires (71,0 %). Les effets plafond (pertinence et respect des consignes toujours à 5) limitent aussi la discrimination. Des échantillons plus grands et des évaluations répétées sont nécessaires.

## 10. Expérience : fine-tuning LoRA du juge par paires

Une expérience séparée, menée indépendamment dans Colab, effectue le fine-tuning d'un petit juge par paires plutôt que de s'appuyer uniquement sur le prompt. La configuration et les résultats sur le jeu de validation sont les suivants :

| Élément | Valeur |
| --- | --- |
| Modèle de base | Qwen2.5-1.5B-Instruct |
| Jeu de données | `nvidia/HelpSteer2`, split preference, anglais |
| Taille des données | 8 677 exemples d'entraînement, 448 exemples de validation ; entrées de plus de 3 000 tokens ignorées |
| Méthode de fine-tuning | LoRA, rang r = 16, alpha 32, dropout 0,05, sur les projections q/k/v/o |
| Plan d'entraînement | Une passe, taux d'apprentissage 1e-4, accumulation de gradients 8, Colab T4 gratuit |
| Accord de la baseline | 43,1 % (448 exemples de validation) |
| Baseline toujours « B » | 42,4 % |
| Distribution des étiquettes humaines | A 162 / B 190 / égalité 96 |
| Prédictions avant entraînement | A 77 / B 364 / égalité 7 |
| Prédictions après entraînement | A 78 / B 302 / égalité 68 |
| Accord du modèle entraîné | 53,8 % (+10,7 points par rapport à la baseline) |
| Réponse de référence | **Non disponible dans ce jeu de données** (l'entrée par paires ne peut pas inclure de réponse de référence, contrairement au pipeline principal du juge) |

Sur les 448 exemples de validation HelpSteer2 laissés de côté, l'accord avec la préférence humaine passe de 43,1 % avant entraînement à 53,8 % après entraînement (+10,7 points), au-dessus de la baseline toujours « B » de 42,4 %. La distribution des prédictions évolue de A 77 / B 364 / égalité 7 avant entraînement à A 78 / B 302 / égalité 68 après entraînement, face à des étiquettes humaines de A 162 / B 190 / égalité 96 : après entraînement, le modèle prédit beaucoup plus d'égalités et moins de verdicts B, tandis que les prédictions A restent presque inchangées. Le score de la baseline toujours « B », proche de la baseline (42,4 % vs 43,1 %), est une vérification utile que le gain n'est pas dû uniquement à un déséquilibre de position ou de classe. Comme ce jeu de données ne contient pas de réponse de référence, le juge par paires fine-tuné fonctionne sans l'ancrage factuel utilisé par le juge à base de prompts de la section 6. Le résultat provient d'une exécution unique d'un petit modèle (1,5B) sur des données uniquement anglaises ; le modèle fine-tuné n'est pas intégré au pipeline et n'a pas été comparé au juge Qwen 3.8 sur les mêmes données. Cette expérience est distincte des résultats pilotes de la section 8.

## 11. Limites

- **Échelle du pilote :** l'exécution jugée couvre 8 questions x 3 modèles = 24 réponses, et non le périmètre complet de 100–200 questions. Seules 8 questions sur 20 éligibles ont été jugées ; le benchmark lui-même compte 220 questions dans 12 catégories. Tous les coefficients de fiabilité ont des intervalles de confiance larges et sont dominés par quelques éléments.
- **Un seul évaluateur humain :** un seul évaluateur (`chaimaa`) a noté les 24 réponses, l'accord inter-évaluateurs est donc inconnu et la référence humaine elle-même a un bruit inconnu. L'échantillon humain de 30 questions (90 réponses sur trois modèles) n'a pas été noté pour ce pilote.
- **Un seul échantillon de référence humaine :** les notations humaines ne couvrent que les questions du pilote, et il n'existe pas de notation humaine pour le benchmark complet.
- **Indulgence et effet plafond du juge :** écart moyen de 0,45 point en faveur du juge ; pertinence et respect des consignes constants à 5/5 ; la plupart des scores sont 4 ou 5, ce qui comprime le Spearman et le kappa.
- **Cohérence non mesurée :** aucune évaluation répétée n'a été réalisée, la stabilité test-retest et l'ICC du juge sont donc inconnus.
- **Constat de verbosité par paires :** les réponses les plus longues remportent 71,0 % des verdicts par paires hors égalité malgré l'absence de corrélation positive en notation individuelle ; cela peut refléter une préférence par paires de type modèle de récompense ou un artefact de petit échantillon et nécessite une exécution plus grande.
- **Réserves d'indépendance dans les tests de biais :** les tests binomiaux de position et de verbosité traitent les verdicts normaux et inversés (ou les paires répétées) comme indépendants ; les p-values sont optimistes. Les intervalles de confiance sont larges avec 8 questions.
- **Lacunes sur la latence et le coût :** la latence a été mesurée une fois par réponse, sans répétition ni analyse par médiane et percentiles comme recommandé ; `cost_usd` est incomplet (cohere renseigné, groq null, zai 0.0) et aucun tableau de tarifs avec date n'est enregistré (`TODO`).
- **Lacunes de preuves pour le choix des modèles :** les identifiants et les paramètres de génération sont enregistrés, mais les comparaisons de qualité, les notes de licence, le coût et les tarifs, ainsi que les preuves de latence et de disponibilité antérieures à la sélection ne figurent pas dans le dépôt (`TODO`).
- **Langue des prompts :** les prompts du juge sont rédigés en français ; les justifications suivent la langue de la question et les clés JSON sont en anglais. Ce point est documenté ici pour la reproductibilité.
- **Réserve liée au dépôt et aux tests :** la plupart des fichiers générés dans `results/` sont ignorés par Git, reproduire le rapport nécessite donc de régénérer les sorties locales ; sur un clone propre, les quatre tests de `tests/test_dataset.py` qui nécessitent `data/raw/eu_mmlu` échouent tant qu'EU-MMLU brut n'est pas téléchargé (234 tests réussissent et 4 échouent sur ce clone ; `ruff check .` réussit).
- **Portée de l'expérience LoRA :** le résultat de fine-tuning (53,8 % vs 43,1 % pour la baseline) provient d'une exécution unique d'un petit modèle (1,5B) sur des données HelpSteer2 uniquement anglaises et sans réponses de référence ; le modèle n'est pas intégré au pipeline et n'a pas été comparé au juge Qwen 3.8 sur les mêmes données.

## 12. Travaux futurs

1. **Expérience jugée complète :** exécuter le juge sur 100–220 questions et toutes les réponses des candidats, avec l'échantillon humain de 30 questions noté par au moins deux évaluateurs indépendants ; rapporter l'accord inter-évaluateurs et l'accord humain/juge sur le plus grand échantillon.
2. **Campagne de cohérence :** exécuter `scripts/run_consistency.py` pour K = 3 répétitions sur un sous-ensemble représentatif et analyser l'ICC(1,1), la correspondance exacte et les éléments instables (`TODO` dans ce rapport).
3. **Reproductibilité de la latence et du coût :** répéter les mesures de latence (médiane et percentiles), enregistrer les tarifs des fournisseurs avec leur date et corriger la collecte de `cost_usd` pour tous les fournisseurs candidats (tableau de tarifs `TODO`).
4. **Justification du choix des modèles :** documenter pourquoi groq/openai/gpt-oss-120b, zai/glm-4.5-flash, cohere/command-r7b-12-2024 et le juge groq/qwen/qwen3.8-27b ont été retenus, y compris la qualité, le coût, la latence, la disponibilité, les licences et les versions.
5. **Calibration du juge :** étudier l'indulgence et les effets plafond (par exemple ajustements de la grille ou du prompt, critères plus discriminants ou normalisation des scores) et valider le constat de verbosité par paires sur davantage de questions.
6. **Expérience de fine-tuning LoRA :** prolonger le résultat unique, uniquement anglais et sur modèle 1,5B (53,8 % vs 43,1 % pour la baseline sur 448 exemples de validation) en le reproduisant, en intégrant le juge par paires fine-tuné au pipeline et en le comparant au juge Qwen 3.8 sur les mêmes données.
7. **Préparation de la version finale :** décider comment empaqueter les résultats ignorés par Git (artefacts d'exécution et rapports) pour la démonstration et l'archive, et garder les commandes du README et du rapport alignées sur l'état publié.

## 13. Conclusion

Le projet livre un pipeline LLM-as-a-Judge complet et reproductible : un benchmark bilingue validé de 220 questions, trois intégrations de modèles candidats via LiteLLM, un juge robuste avec validation JSON stricte et protections contre l'injection, un classement par paires avec contrôle des ordres inversés, des outils de notation humaine en aveugle, des analyses de fiabilité et un tableau de bord. Sur le pilote du 2026-12-17 (24 réponses, 8 questions, 1 évaluateur), le juge est fortement d'accord avec l'évaluateur humain sur l'exactitude (Spearman 0,72, κ pondéré 0,92, MAE 0,21), mais seulement modérément sur le score global (Spearman 0,55, κ pondéré 0,23, MAE 0,45), est plus indulgent de 0,45 point, ne montre aucun biais de position clair, présente une préférence significative pour la réponse la plus longue par paires (71,0 %) et n'a pas encore vu sa cohérence ni ses compromis de coût mesurés. Ces constats de pilote valident la méthodologie ; l'expérience à plus grande échelle, les exécutions répétées de cohérence, les mesures complètes de coût et de latence et la justification du choix des modèles restent les prochaines étapes. Séparément, une expérience LoRA à exécution unique a amélioré l'accord par paires sur le jeu de validation de 43,1 % à 53,8 %, mais elle reste un résultat sur petit modèle et données uniquement anglaises, non intégré au pipeline et non comparé au juge Qwen 3.8 sur les mêmes données.

## Annexe A. Fichiers clés et commandes de reproduction

### Fichiers clés

| Fichier | Contenu |
| --- | --- |
| `data/benchmark/benchmark.json` | Benchmark bilingue de 220 questions |
| `results/judge_runs/2026-12-17/manifest.json` | Métadonnées de l'exécution pilote (versionnées) |
| `results/judge_runs/2026-12-17/responses/judge_subset.json` | 24 réponses candidats utilisées dans le pilote (local/ignoré par Git) |
| `results/judge_runs/2026-12-17/evaluations/evaluations_judge_subset.json` | 24 évaluations du juge |
| `results/judge_runs/2026-12-17/pairwise/pairwise_judge_subset.json` | 48 comparaisons par paires |
| `results/judge_runs/2026-12-17/rankings/ranking_judge_subset.json` / `.csv` | Classement fusionné et résultats en face-à-face |
| `results/judge_runs/2026-12-17/reports/human_agreement.json` / `.csv` | Rapport d'accord humain/juge |
| `results/judge_runs/2026-12-17/reports/position_bias.json` | Rapport de biais de position |
| `results/judge_runs/2026-12-17/reports/verbosity_bias.json` | Rapport de biais de verbosité |
| `results/human_ratings/human_ratings_chaimaa.json` | Notations humaines en aveugle (24 réponses, 1 évaluateur) |
| `results/human_ratings/sample_manifest.json` | Manifeste reproductible de l'échantillon humain de 30 questions |
| `docs/reliability/human_vs_judge_2026-12-17.md` | Note détaillée de fiabilité du pilote |
| `README.md`, `dashboard/README.md`, `src/judge/README.md` | Documentation d'utilisation et des modules |

### Commandes hors ligne (sans API)

```bash
python scripts/validate_benchmark.py
python -m pytest
ruff check .

python -m src.reliability.human_agreement \
    --run-dir results/judge_runs/2026-12-17 \
    --human results/human_ratings/human_ratings_chaimaa.json
python -m src.reliability.position_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.verbosity_bias --run-dir results/judge_runs/2026-12-17
python -m src.reliability.consistency --run-dir results/judge_runs/2026-12-17  # s'arrête tant que les répétitions n'existent pas

python scripts/run_judge_real.py --dry-run
streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17
```

### Commandes API (non exécutées pour ce rapport)

```bash
python scripts/test_candidate_apis.py
python scripts/try_judge.py
python scripts/run_judge_real.py --real --responses results/test_run_3q.json \
    --n 8 --seed 42 --out-dir results/judge_runs/<run-id>
python scripts/run_consistency.py --run-dir results/judge_runs/2026-12-17 --k 3 --limit 20
```

Note : `human_agreement` exige `--human results/human_ratings/human_ratings_chaimaa.json` pour les notations versionnées ; la valeur par défaut de la CLI, `results/human_ratings/human_ratings.json`, n'existe pas. L'exécution pilote utilise `results/test_run_3q.json`, qui est ignoré par Git et doit être disponible localement pour rejouer la commande réelle du juge.
