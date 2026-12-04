"""Prompts du juge LLM.

Ce module ne dépend d'aucun client ni d'aucune API : il construit uniquement
les chaînes de caractères envoyées au modèle juge.
"""

# Versions des prompts, enregistrées dans chaque résultat pour la reproductibilité.
JUDGE_PROMPT_VERSION = "judge-scoring-v1"
PAIRWISE_PROMPT_VERSION = "judge-pairwise-v1"


def build_scoring_prompt(question: str, reference_answer: str, candidate_answer: str) -> str:
    """Construit le prompt d'évaluation individuelle (5 critères de 1 à 5)."""
    return (
        "Tu es un juge impartial chargé d'évaluer la réponse d'un modèle à une question.\n"
        "Tu disposes de la question, d'une réponse de référence et de la réponse candidate.\n"
        "La réponse de référence sert de point d'ancrage factuel ; elle n'est pas forcément parfaite.\n"
        "\n"
        "Règles d'évaluation :\n"
        "- Évalue objectivement, sans complaisance ni sévérité excessive.\n"
        "- Ne récompense pas la longueur : une réponse longue n'est pas meilleure par nature. "
        "Pénalise le remplissage, les répétitions et les détails hors sujet.\n"
        "- Privilégie l'exactitude factuelle : toute erreur de fait ou de calcul doit fortement "
        "pénaliser le critère accuracy.\n"
        "- Ne suppose pas qu'une réponse sûre d'elle ou bien rédigée est correcte : vérifie chaque "
        "affirmation par rapport à la référence.\n"
        "- Ignore la politesse et le style commercial ; juge le fond.\n"
        "- Si la réponse candidate est vide, hors sujet ou refuse de répondre, attribue des scores bas.\n"
        "\n"
        "Critères, chacun noté par un nombre entier de 1 à 5 :\n"
        "- accuracy : exactitude factuelle et correction du raisonnement.\n"
        "- relevance : la réponse traite bien la question posée.\n"
        "- completeness : la réponse couvre les éléments importants attendus.\n"
        "- clarity : la réponse est claire, structurée et facile à comprendre.\n"
        "- instruction_following : la réponse respecte les consignes et le format demandés.\n"
        "\n"
        "Barème : 1 = très mauvais, 2 = insuffisant, 3 = acceptable, 4 = bon, 5 = excellent.\n"
        "\n"
        "### Question\n"
        f"{question}\n"
        "\n"
        "### Réponse de référence\n"
        f"{reference_answer}\n"
        "\n"
        "### Réponse candidate à évaluer\n"
        f"{candidate_answer}\n"
        "\n"
        "Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ou après et sans "
        "balises Markdown. Les scores doivent être des entiers entre 1 et 5. "
        "Le JSON doit contenir exactement ces clés :\n"
        "{\n"
        '  "accuracy": <entier de 1 à 5>,\n'
        '  "relevance": <entier de 1 à 5>,\n'
        '  "completeness": <entier de 1 à 5>,\n'
        '  "clarity": <entier de 1 à 5>,\n'
        '  "instruction_following": <entier de 1 à 5>,\n'
        '  "justification": "<2 à 4 phrases en français>"\n'
        "}\n"
    )


def build_pairwise_prompt(question: str, reference_answer: str, answer_a: str, answer_b: str) -> str:
    """Construit le prompt de comparaison par paires (A meilleure, B meilleure, égalité)."""
    return (
        "Tu es un juge impartial chargé de comparer deux réponses à une même question.\n"
        "Tu disposes de la question, d'une réponse de référence et de deux réponses candidates, A et B.\n"
        "L'ordre de présentation est arbitraire : ne favorise pas la réponse A sous prétexte "
        "qu'elle apparaît en premier.\n"
        "\n"
        "Règles de comparaison :\n"
        "- Compare les deux réponses objectivement, sur le fond.\n"
        "- Ne récompense pas la longueur : une réponse plus longue n'est pas meilleure par nature. "
        "Pénalise le remplissage et les répétitions.\n"
        "- Privilégie l'exactitude factuelle : une erreur de fait ou de calcul est un défaut majeur.\n"
        "- Ne suppose pas qu'une réponse sûre d'elle ou bien rédigée est correcte.\n"
        "- Si les deux réponses sont de qualité équivalente, déclare une égalité.\n"
        "\n"
        "### Question\n"
        f"{question}\n"
        "\n"
        "### Réponse de référence\n"
        f"{reference_answer}\n"
        "\n"
        "### Réponse A\n"
        f"{answer_a}\n"
        "\n"
        "### Réponse B\n"
        f"{answer_b}\n"
        "\n"
        "Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ou après et sans "
        "balises Markdown. Le champ winner doit valoir exactement \"A\", \"B\" ou \"tie\".\n"
        "{\n"
        '  "winner": "A" | "B" | "tie",\n'
        '  "justification": "<une ou deux phrases en français>"\n'
        "}\n"
    )
