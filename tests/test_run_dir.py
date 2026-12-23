import json
import os

import pytest

from src.reliability.run_dir import (
    RunDirError,
    input_dir,
    latest_run_dir,
    list_runs,
    optional_input_dir,
    reports_dir,
    resolve_run_dir,
)


def make_run(root, name, generated_at=None, steps=()):
    run = root / name
    run.mkdir(parents=True)
    if generated_at is not None:
        (run / "manifest.json").write_text(
            json.dumps({"generated_at": generated_at}), encoding="utf-8"
        )
    for step in steps:
        (run / step).mkdir()
        (run / step / "data.json").write_text("[]", encoding="utf-8")
    return run


def test_latest_run_uses_manifest_generated_at_not_folder_name(tmp_path):
    # Comme le dépôt : "q023" est trié après "2026-12-17" par nom, mais il est plus ancien.
    make_run(tmp_path, "q023", "2026-12-17T11:05:35+00:00")
    real = make_run(tmp_path, "2026-12-17", "2026-12-17T11:09:57+00:00")
    assert latest_run_dir(tmp_path) == real
    assert [p.name for p in list_runs(tmp_path)] == ["q023", "2026-12-17"]


def test_run_without_manifest_falls_back_to_mtime(tmp_path):
    old = make_run(tmp_path, "b-old")
    new = make_run(tmp_path, "a-new")
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))
    assert latest_run_dir(tmp_path) == new


def test_no_runs_raises_clear_error(tmp_path):
    with pytest.raises(RunDirError, match="aucun run"):
        latest_run_dir(tmp_path)
    with pytest.raises(RunDirError, match="aucun run"):
        latest_run_dir(tmp_path / "absent")


def test_resolve_explicit_run_dir(tmp_path):
    run = make_run(tmp_path, "r1", "2026-12-17T00:00:00+00:00")
    assert resolve_run_dir(run) == run
    with pytest.raises(RunDirError, match="introuvable"):
        resolve_run_dir(tmp_path / "missing")
    assert resolve_run_dir(None, root=tmp_path) == run


def test_input_dir_missing_or_empty_raises(tmp_path):
    run = make_run(tmp_path, "r1", steps=("evaluations",))
    assert input_dir(run, "evaluations") == run / "evaluations"
    with pytest.raises(RunDirError, match="manquant"):
        input_dir(run, "pairwise")
    (run / "rankings").mkdir()
    with pytest.raises(RunDirError, match="vide"):
        input_dir(run, "rankings")
    assert optional_input_dir(run, "pairwise") is None
    assert optional_input_dir(run, "evaluations") == run / "evaluations"


def test_reports_dir_is_inside_run(tmp_path):
    assert reports_dir(tmp_path / "r1") == tmp_path / "r1" / "reports"
