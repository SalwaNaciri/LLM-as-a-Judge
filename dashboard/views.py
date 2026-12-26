"""Sections du dashboard (squelette : contenu détaillé ajouté par l'issue #26)."""

from collections.abc import Callable
from dataclasses import dataclass, field

import streamlit as st

from dashboard.data import ResultsBundle


@dataclass
class Filters:
    """Filtres partagés choisis dans la barre latérale (vide = pas de filtre)."""

    categories: list[str] = field(default_factory=list)
    question_types: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)

    def as_kwargs(self) -> dict[str, list[str]]:
        return {
            "categories": self.categories,
            "question_types": self.question_types,
            "models": self.models,
        }


def empty_state(what: str, how: str) -> None:
    """Message affiché quand une source de données est absente."""
    st.info(f"Aucune donnée pour : {what}.\n\n{how}")


def _placeholder(title: str, description: str, sources: list[str]) -> Callable:
    def render(bundle: ResultsBundle, filters: Filters) -> None:
        st.header(title)
        st.caption(description)
        found = {name: len(bundle.files.get(name, [])) for name in sources}
        st.write({f"{name} (fichiers)": count for name, count in found.items()})
        if not any(found.values()):
            empty_state(
                ", ".join(sources),
                f"Les fichiers sont attendus dans `{bundle.root}/` (dossiers {', '.join(sources)}).",
            )
        st.info("Section en construction (issue #26).")

    return render


SECTIONS: dict[str, Callable[[ResultsBundle, Filters], None]] = {
    "Vue d'ensemble": _placeholder(
        "Vue d'ensemble",
        "Jeu de données, exécutions et volumes.",
        ["responses", "evaluations"],
    ),
    "Comparaison des modèles": _placeholder(
        "Comparaison des modèles",
        "Scores par critère, latence et coût.",
        ["responses", "evaluations"],
    ),
    "Détails": _placeholder(
        "Détails", "Réponses, justification et scores par question.", ["evaluations"]
    ),
    "Fiabilité du juge": _placeholder(
        "Fiabilité du juge",
        "Accord humain/juge, biais de position et de verbosité, cohérence.",
        ["reports"],
    ),
    "Classement": _placeholder(
        "Classement",
        "Victoires / défaites / égalités en pairwise.",
        ["rankings", "pairwise"],
    ),
}
