"""scripts/null_far.py: the null-challenger FAR simulation runs end to end without touching results/."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_script():
    spec = importlib.util.spec_from_file_location("null_far", ROOT / "scripts/null_far.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _snapshot(path):
    if not path.exists():
        return None
    return sorted((str(p.relative_to(path)), p.stat().st_mtime_ns, p.stat().st_size)
                  for p in [path, *path.rglob("*")])


def test_null_far_runs_in_a_temporary_root(tmp_path):
    from aif import ladder

    null_far = _load_script()
    results = ROOT / "results"
    before = _snapshot(results)
    root_before = ladder.ROOT
    out = tmp_path / "far.csv"
    work = tmp_path / "work"

    summary = null_far.main(["--replicates", "1", "--n-configs", "2", "--max-updates", "3", "--patience", "2",
                             "--stage1-seeds", "0", "--stage2-seeds", "0", "--workers", "1",
                             "--out", str(out), "--work-dir", str(work)])

    table = pd.read_csv(out)
    assert len(table) == 1 and summary["replicates"] == 1
    assert table.decision.iloc[0] in ("kept", "reverted")
    assert 0 <= table.fold_wins.iloc[0] <= 5
    assert table.filter(like="ce_challenger_").notna().all().all()
    assert 0.0 <= summary["far"] <= 1.0 and summary["accepted"] == int(table.decision.iloc[0] == "kept")

    assert ladder.ROOT == root_before                 # the patch is undone
    assert _snapshot(results) == before               # the repository's results/ is neither created nor changed
    assert (work / "results/L1/selection.json").exists()

    # the null challenger changes exactly one spec key relative to the champion
    l1 = yaml.safe_load((work / "configs/L1.yaml").read_text(encoding="utf-8"))
    l3 = yaml.safe_load((work / "configs/L3.yaml").read_text(encoding="utf-8"))
    changes = ladder._changes(l1["spec"], ladder.resolve_spec(l3, l1["spec"]))
    assert list(changes) == ["features.noise"]
    ladder.one_change_check(l1["spec"], ladder.resolve_spec(l3, l1["spec"]))


class _Stop(Exception):
    pass


def test_work_dir_must_be_new_or_empty(tmp_path, monkeypatch):
    """R02: a non-empty --work-dir is refused before anything is built or deleted."""
    import pytest
    from aif import ladder, manifest

    null_far = _load_script()
    monkeypatch.setattr(null_far, "build_root", lambda *a, **k: pytest.fail("built in a non-empty directory"))
    monkeypatch.setattr(null_far, "run_replicates", lambda *a, **k: pytest.fail("ran in a non-empty directory"))
    work = tmp_path / "work"
    (work / "results/L1").mkdir(parents=True)
    (work / "results/L1/selection.json").write_text("{}", encoding="utf-8")
    (work / "notes.txt").write_text("keep me", encoding="utf-8")
    before = _snapshot(work)
    root, gate = ladder.ROOT, manifest.gate
    with pytest.raises(SystemExit) as error:
        null_far.main(["--replicates", "1", "--work-dir", str(work)])
    assert error.value.code == 2
    assert _snapshot(work) == before
    assert (work / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert ladder.ROOT == root and manifest.gate is gate


def test_work_dir_new_or_empty_is_accepted(tmp_path, monkeypatch):
    import pytest
    from aif import ladder, manifest

    null_far = _load_script()
    root, gate = ladder.ROOT, manifest.gate
    seen = []

    def stop(work, args, workers):
        seen.append((work, manifest.gate is not gate, ladder.ROOT == work))
        raise _Stop

    monkeypatch.setattr(null_far, "run_replicates", stop)
    for name in ("new", "empty"):
        work = tmp_path / name
        if name == "empty":
            work.mkdir()
        with pytest.raises(_Stop):
            null_far.main(["--replicates", "1", "--work-dir", str(work)])
        assert (work / "configs/protocol.yaml").is_file()  # build_root ran
        assert seen[-1] == (work.resolve(), True, True)  # inside: the gate is bypassed, the root switched
        assert ladder.ROOT == root and manifest.gate is gate  # both restored afterwards
