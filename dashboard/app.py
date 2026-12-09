"""Dashboard Streamlit du benchmark LLM-as-a-Judge.

Lancement depuis la racine du dépôt :

    streamlit run dashboard/app.py

Le dashboard lit uniquement les fichiers de `results/` (aucune clé API ni appel
réseau). Le dossier racine des résultats est modifiable dans la barre latérale
ou via la variable d'environnement DASHBOARD_RESULTS_ROOT.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.data import ResultsBundle, filter_options, load_bundle
from dashboard.views import SECTIONS, Filters

DEFAULT_ROOT = os.getenv("DASHBOARD_RESULTS_ROOT", str(ROOT / "results"))
QUESTIONS_PATH = ROOT / "data" / "benchmark" / "benchmark.json"


@st.cache_data(show_spinner="Chargement des résultats…")
def cached_bundle(
    results_root: str, questions_path: str, include_samples: bool
) -> ResultsBundle:
    """Chargeur unique mis en cache, partagé par toutes les sections."""
    return load_bundle(results_root, questions_path, include_samples=include_samples)


def sidebar_filters(options: dict[str, list[str]]) -> Filters:
    """Filtres partagés par toutes les sections."""
    st.sidebar.subheader("Filtres")
    return Filters(
        categories=st.sidebar.multiselect("Catégorie", options["category"]),
        question_types=st.sidebar.multiselect(
            "Type de question", options["question_type"]
        ),
        models=st.sidebar.multiselect("Modèle", options["model"]),
    )


def main() -> None:
    st.set_page_config(page_title="LLM-as-a-Judge", page_icon="⚖️", layout="wide")

    st.sidebar.title("LLM-as-a-Judge")
    section = st.sidebar.radio("Section", list(SECTIONS), key="section")

    with st.sidebar.expander("Données", expanded=False):
        results_root = st.text_input(
            "Dossier des résultats", DEFAULT_ROOT, key="results_root"
        )
        include_samples = st.checkbox(
            "Inclure les fichiers d'exemple (sample_*)",
            value=False,
            help="Données synthétiques de démonstration, pas des résultats réels.",
        )
        if st.button("Recharger les fichiers"):
            cached_bundle.clear()

    bundle = cached_bundle(results_root, str(QUESTIONS_PATH), include_samples)
    filters = sidebar_filters(filter_options(bundle))

    for warning in bundle.warnings:
        st.sidebar.warning(warning)

    SECTIONS[section](bundle, filters)


main()
