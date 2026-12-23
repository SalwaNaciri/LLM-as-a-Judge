"""Commandes de la notation humaine à l'aveugle.

Exemples (depuis la racine du dépôt) :

    python scripts/human_rating.py sample
    python scripts/human_rating.py template --run-dir results/judge_runs/2026-12-17
    python scripts/human_rating.py template --responses results/responses/<fichier>.json
    python scripts/human_rating.py validate results/human_ratings/ratings_*.csv
    python scripts/human_rating.py unblind results/human_ratings/ratings_*.csv [--allow-partial]

`template --run-dir` note toutes les réponses jugées d'un run (dossier
<run-dir>/responses/), sans lire evaluations/, pairwise/ ni rankings/.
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
    build_rating_template,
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


def _run_responses(run_dir: Path) -> tuple[list[dict], int]:
    """Réponses jugées d'un run (<run-dir>/responses/*.json) et graine du manifeste."""
    folder = run_dir / "responses"
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"aucune réponse dans {folder} : vérifiez --run-dir")
    responses: list[dict] = []
    for path in files:
        data = _load(path)
        if isinstance(data, list):
            responses.extend(r for r in data if isinstance(r, dict))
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
    rows, key, missing = build_rating_template(sample, responses, seed=seed)
    write_csv(rows, args.template)
    _dump(key, args.key)
    print(f"{len(rows)} réponses à noter -> {args.template} (clé : {args.key})")
    if missing:
        print(
            f"Attention : {len(missing)} question(s) sans réponse exploitable : {missing}"
        )
    return 0


def _rows(paths: list[Path]) -> list[dict]:
    """Lignes de toutes les grilles ; une grille vide (en-tête seul) est une erreur."""
    rows: list[dict] = []
    for path in paths:
        file_rows = read_csv(path)
        if not file_rows:
            raise ValueError(f"{path} : grille vide (aucune ligne de note)")
        rows.extend(file_rows)
    return rows


def cmd_validate(args) -> int:
    key = _load(args.key)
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
