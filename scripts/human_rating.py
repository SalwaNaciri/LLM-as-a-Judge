"""Commandes de la notation humaine à l'aveugle.

Exemples (depuis la racine du dépôt) :

    python scripts/human_rating.py sample
    python scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17
    python scripts/human_rating.py template --responses results/responses/<fichier>.json
    python scripts/human_rating.py validate results/human_ratings/ratings_*.csv
    python scripts/human_rating.py unblind results/human_ratings/ratings_*.csv [--allow-partial]

`template --run-dir` note les réponses d'un run (<run-dir>/responses/) que le
juge a évaluées avec succès. Dans evaluations/, seules les clés
(question_id, model) et le statut sont lus : aucune note ni justification
n'est affichée. pairwise/ et rankings/ ne sont jamais ouverts.
`template --responses` utilise l'échantillon de 30 questions (manifeste).

Voir docs/reliability/human_rating.md pour la procédure complète.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.reliability.human_rating import (
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SEED,
    blinding_key_file,
    build_rating_template,
    key_ratings,
    new_salt,
    read_csv,
    sample_manifest,
    select_sample,
    unblind_ratings,
    validate_ratings,
    write_csv,
)

BENCHMARK = Path("data/benchmark/benchmark.json")
OUT_DIR = Path("results/human_ratings")
MANIFEST = OUT_DIR / "sample_manifest.json"
TEMPLATE = OUT_DIR / "rating_template.csv"
KEY = OUT_DIR / "blinding_key.json"
OUTPUT = OUT_DIR / "human_ratings.json"


def _load(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _dump(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def cmd_sample(args) -> int:
    sample = select_sample(args.benchmark, size=args.size, seed=args.seed)
    manifest = sample_manifest(sample, seed=args.seed, source=args.benchmark)
    _dump(manifest, args.manifest)
    print(f"{len(sample)} questions -> {args.manifest}")
    print(json.dumps(manifest["by_question_type"]), json.dumps(manifest["by_language"]))
    return 0


def _records(folder: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        data = _load(path)
        if isinstance(data, list):
            records.extend(r for r in data if isinstance(r, dict))
    return records


def _judged_pairs(run_dir: Path) -> set[tuple[str, str]] | None:
    """(question_id, model) évalués avec succès par le juge, ou None si inconnu.

    Ne lit que les clés et le statut des évaluations, jamais les notes.
    """
    folder = run_dir / "evaluations"
    if not folder.is_dir() or not any(folder.glob("*.json")):
        return None
    return {
        (str(e.get("question_id")), str(e.get("model")))
        for e in _records(folder)
        if e.get("status") == "success"
    }


def _run_responses(run_dir: Path) -> tuple[list[dict], int]:
    """Réponses d'un run évaluées par le juge, et graine du manifeste."""
    folder = run_dir / "responses"
    responses = _records(folder)
    if not responses:
        raise FileNotFoundError(f"aucune réponse dans {folder} : vérifiez --run-dir")
    judged = _judged_pairs(run_dir)
    if judged is None:
        print(
            f"Attention : pas d'évaluations dans {run_dir / 'evaluations'} ; "
            "toutes les réponses réussies sont retenues."
        )
    else:
        kept = [
            r
            for r in responses
            if (str(r.get("question_id")), str(r.get("model"))) in judged
        ]
        dropped = len(responses) - len(kept)
        if dropped:
            print(f"{dropped} réponse(s) non évaluée(s) par le juge écartée(s).")
        responses = kept
    manifest_path = run_dir / "manifest.json"
    seed = DEFAULT_SEED
    if manifest_path.is_file():
        seed = int(_load(manifest_path).get("seed", DEFAULT_SEED))
    return responses, seed


def cmd_template(args) -> int:
    benchmark = _load(args.benchmark)
    if args.run_dir is not None:
        try:
            responses, seed = _run_responses(args.run_dir)
        except FileNotFoundError as exc:
            print(f"Erreur : {exc}")
            return 1
        wanted = {str(r.get("question_id")) for r in responses}
    else:
        manifest = _load(args.manifest)
        responses, seed = _load(args.responses), manifest["seed"]
        wanted = set(manifest["question_ids"])
    sample = [q for q in benchmark["questions"] if str(q.get("question_id")) in wanted]
    unknown = sorted(wanted - {str(q.get("question_id")) for q in sample})
    if unknown:
        print(f"Attention : question(s) absente(s) du benchmark : {unknown}")
    salt = new_salt()
    rows, key, missing = build_rating_template(sample, responses, seed=seed, salt=salt)
    write_csv(rows, args.template)
    _dump(blinding_key_file(key, salt=salt, seed=seed), args.key)
    print(f"{len(rows)} réponses à noter -> {args.template} (clé : {args.key})")
    if missing:
        print(
            f"Attention : {len(missing)} question(s) sans réponse exploitable : {missing}"
        )
    return 0


def _rows(paths: list[Path]) -> list[dict]:
    """Lignes de toutes les grilles ; chaque grille vide (en-tête seul) est signalée."""
    rows: list[dict] = []
    empty: list[str] = []
    for path in paths:
        file_rows = read_csv(path)
        if not file_rows:
            empty.append(str(path))
        rows.extend(file_rows)
    if empty:
        raise ValueError(
            "grille(s) vide(s) (aucune ligne de note) : " + ", ".join(empty)
        )
    return rows


def cmd_validate(args) -> int:
    key = key_ratings(_load(args.key))
    try:
        rows = _rows(args.ratings)
    except ValueError as exc:
        print(f"Erreur : {exc}")
        return 1
    report = validate_ratings(rows, expected_rating_ids=list(key))
    for error in report.errors:
        print(
            f"ligne {error['row']} [{error['scorer']}] {error['rating_id']} "
            f"{error['field']} : {error['message']}"
        )
    for scorer, entry in report.coverage.items():
        print(f"{scorer}: {entry['valid_ratings']}/{entry['expected']} notes valides")
    print("OK" if report.ok else f"{len(report.errors)} erreur(s)")
    return 0 if report.ok else 1


def cmd_unblind(args) -> int:
    try:
        records = unblind_ratings(
            _rows(args.ratings), _load(args.key), allow_partial=args.allow_partial
        )
    except ValueError as exc:
        print(f"Erreur : {exc}")
        return 1
    _dump(records, args.output)
    print(f"{len(records)} notes -> {args.output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--key", type=Path, default=KEY)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample", help="tirer l'échantillon et écrire le manifeste")
    p.add_argument("--size", type=int, default=DEFAULT_SAMPLE_SIZE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("template", help="générer la grille à l'aveugle et la clé")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run-dir",
        type=Path,
        help="run du juge : noter toutes ses réponses (<run-dir>/responses/)",
    )
    source.add_argument(
        "--responses", type=Path, help="réponses du runner, filtrées sur l'échantillon"
    )
    p.add_argument("--template", type=Path, default=TEMPLATE)
    p.set_defaults(func=cmd_template)

    p = sub.add_parser("validate", help="valider des grilles remplies")
    p.add_argument("ratings", type=Path, nargs="+")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("unblind", help="lever l'aveugle et écrire human_ratings.json")
    p.add_argument("ratings", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument(
        "--allow-partial",
        action="store_true",
        help="accepter des correcteurs qui n'ont pas noté toute la grille",
    )
    p.set_defaults(func=cmd_unblind)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
