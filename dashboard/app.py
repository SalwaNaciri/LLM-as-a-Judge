"""Dashboard Streamlit du benchmark LLM-as-a-Judge.

Lancement depuis la racine du dépôt :

    streamlit run dashboard/app.py                                        # run le plus récent
    streamlit run dashboard/app.py -- --run-dir results/judge_runs/2026-12-17

Le dashboard lit uniquement les fichiers d'UN run du juge,
results/judge_runs/<run-id>/ (aucune clé API ni appel réseau), sauf la section
« Test en direct » qui appelle les API des modèles et du juge. Le run vient de
--run-dir, sinon de la variable DASHBOARD_RUN_DIR, sinon c'est le plus récent ;
il peut être changé dans la barre latérale. DASHBOARD_RUNS_ROOT change le
dossier qui contient les runs.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.data import ResultsBundle, RunDirError, filter_options, load_bundle
from dashboard.views import SECTIONS, Filters
from src.reliability.run_dir import list_runs

RUNS_ROOT = Path(os.getenv("DASHBOARD_RUNS_ROOT", str(ROOT / "results" / "judge_runs")))
QUESTIONS_PATH = ROOT / "data" / "benchmark" / "benchmark.json"


def requested_run_dir() -> str | None:
    """--run-dir (après `--` dans streamlit run), sinon DASHBOARD_RUN_DIR."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-dir", default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.run_dir or os.getenv("DASHBOARD_RUN_DIR") or None


@st.cache_data(show_spinner="Chargement des résultats…")
def cached_bundle(
    run_dir: str | None, questions_path: str, include_samples: bool, runs_root: str
) -> ResultsBundle:
    """Chargeur unique mis en cache, partagé par toutes les sections."""
    return load_bundle(
        run_dir, questions_path, include_samples=include_samples, runs_root=runs_root
    )


def run_options() -> list[str]:
    """Runs proposés : celui demandé en premier, puis du plus récent au plus ancien."""
    options = [str(path) for path in reversed(list_runs(RUNS_ROOT))]
    requested = requested_run_dir()
    if requested:
        options = [requested] + [o for o in options if Path(o) != Path(requested)]
    return options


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

    options = run_options()
    with st.sidebar.expander("Données", expanded=False):
        run_dir = (
            st.selectbox(
                "Run", options, format_func=lambda p: Path(p).name, key="run_dir"
            )
            if options
            else None
        )
        include_samples = st.checkbox(
            "Inclure les fichiers d'exemple (sample_*)",
            value=False,
            help="Données synthétiques de démonstration, pas des résultats réels.",
        )
        if st.button("Recharger les fichiers"):
            cached_bundle.clear()

    try:
        bundle = cached_bundle(
            run_dir, str(QUESTIONS_PATH), include_samples, str(RUNS_ROOT)
        )
    except RunDirError as exc:
        st.header("Run introuvable ou incomplet")
        st.error(str(exc))
        st.info(
            "Lancez `scripts/run_judge_real.py` pour produire un run dans "
            "`results/judge_runs/<run-id>/`, ou choisissez un run avec "
            "`streamlit run dashboard/app.py -- --run-dir <dossier>`."
        )
        st.stop()

    st.sidebar.caption(f"Run : `{bundle.root}`")
    filters = sidebar_filters(filter_options(bundle))

    if bundle.missing_optional:
        st.sidebar.info(
            "Étapes absentes de ce run (optionnelles) : "
            + ", ".join(bundle.missing_optional)
        )
    for warning in bundle.warnings:
        st.sidebar.warning(warning)

    SECTIONS[section](bundle, filters)


main()
