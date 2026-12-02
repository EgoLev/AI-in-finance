"""Run identity: source hash, last result-code commit, manifest binding, amendment and clean-tree gate."""

import json
import re
import shutil
import subprocess

import pytest

from aif import ladder, manifest, tune
from test_tune import toy_project

GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]


@pytest.mark.parametrize("name, expected", [("manifest.json.bak", True), ("L1/manifest.json", True),
                                           ("manifest.json.tmp", False)])
def test_manifest_exemptions_are_exact(tmp_path, monkeypatch, name, expected):
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    file = tmp_path / "results" / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(b"test")
    assert bool(manifest.existing_results()) is expected
    monkeypatch.setattr(manifest, "current", lambda: {"manifest_id": "a" * 64})
    monkeypatch.setattr(manifest, "_amended", lambda _: False)
    if expected:
        with pytest.raises(manifest.ManifestMismatch):
            manifest.check()
    else:
        manifest.check()


def _tree(root, source="x = 1\n", config="a: 1\n", newline="\n"):
    """A minimal result-code tree: src module, run.py, requirements and one configuration."""
    for name, text in {"src/aif/a.py": source, "run.py": "import sys\n", "requirements.txt": "numpy==1\n",
                       "configs/s.yaml": config}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.replace("\n", newline).encode("utf-8"))
    return root


def _commit(root, message, *paths):
    subprocess.run(["git", "add", *paths], cwd=root, check=True)
    subprocess.run([*GIT, "commit", "-qm", message], cwd=root, check=True)
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True,
                          capture_output=True).stdout.strip()


# ---- source_hash ----------------------------------------------------------------------------


def test_source_hash_is_crlf_invariant(tmp_path):
    lf, crlf = _tree(tmp_path / "lf", "a = 1\nb = 2\n", "a: 1\nb: 2\n"), _tree(tmp_path / "crlf", "a = 1\nb = 2\n",
                                                                               "a: 1\nb: 2\n", newline="\r\n")
    assert (crlf / "src/aif/a.py").read_bytes() != (lf / "src/aif/a.py").read_bytes()
    assert manifest.source_hash(lf) == manifest.source_hash(crlf) and len(manifest.source_hash(lf)) == 64


def test_source_hash_changes_with_source_config_and_files(tmp_path):
    root = _tree(tmp_path)
    base = manifest.source_hash(root)
    assert manifest.source_hash(root) == base
    seen = {base}
    (root / "src/aif/a.py").write_text("x = 2\n", encoding="utf-8")
    seen.add(manifest.source_hash(root))
    (root / "configs/s.yaml").write_text("a: 2\n", encoding="utf-8")
    seen.add(manifest.source_hash(root))
    (root / "src/aif/b.py").write_text("y = 1\n", encoding="utf-8")  # a new module counts
    seen.add(manifest.source_hash(root))
    (root / "requirements.txt").write_text("numpy==2\n", encoding="utf-8")
    seen.add(manifest.source_hash(root))
    assert len(seen) == 5
    # The path is part of the hash: the same bytes under another name differ.
    (root / "src/aif/b.py").rename(root / "src/aif/c.py")
    assert manifest.source_hash(root) not in seen


def test_source_hash_ignores_files_that_do_not_affect_results(tmp_path):
    root = _tree(tmp_path)
    base = manifest.source_hash(root)
    for other in ("docs/DECISIONS.md", "results/L1/selection.json", "tests/test_x.py", "README.md", "notes.txt"):
        (root / other).parent.mkdir(parents=True, exist_ok=True)
        (root / other).write_text("anything\n", encoding="utf-8")
    (root / "src/aif/data.csv").write_text("not python\n", encoding="utf-8")
    assert manifest.source_hash(root) == base


# ---- code_commit ----------------------------------------------------------------------------


def test_code_commit_is_the_last_commit_touching_result_code(tmp_path):
    root = _tree(tmp_path)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    assert manifest.code_commit(root) == "no-git"  # no commit yet
    first = _commit(root, "code", "src", "run.py", "requirements.txt", "configs")
    assert manifest.code_commit(root) == first and len(first) == 40
    (root / "docs").mkdir()
    (root / "docs/notes.md").write_text("notes\n", encoding="utf-8")
    (root / "results").mkdir()
    (root / "results/x.json").write_text("{}\n", encoding="utf-8")
    docs_commit = _commit(root, "docs and results only", "docs", "results")
    assert docs_commit != first and manifest.code_commit(root) == first  # HEAD moved, result code did not
    (root / "configs/s.yaml").write_text("a: 2\n", encoding="utf-8")
    second = _commit(root, "config", "configs")
    assert manifest.code_commit(root) == second != first
    assert tune.git_commit(root) == second


def test_code_commit_without_git(tmp_path, monkeypatch):
    assert manifest.code_commit(tmp_path) == "no-git"  # no repository
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(tune.subprocess, "check_output", missing)
    assert manifest.code_commit(_tree(tmp_path / "t")) == "no-git"  # no git binary


# ---- current / identity ---------------------------------------------------------------------


def test_current_has_the_binding_fields_and_an_id_over_them_only():
    now = manifest.current()
    assert set(manifest.BINDING) <= set(now) and now["manifest_id"] == manifest.identity(now)
    for key in manifest.BINDING:
        assert manifest.identity({**now, key: "other"}) != now["manifest_id"]
    assert manifest.identity({**now, "created": "later", "history": [1]}) == now["manifest_id"]
    assert now["source_hash"] == manifest.source_hash() and now["data_sha256"] == ladder.protocol()["data"]["sha256"]


# ---- check ----------------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A results root with a copy of the real configuration and decisions document."""
    root = ladder.ROOT
    shutil.copytree(root / "configs", tmp_path / "configs")
    (tmp_path / "docs").mkdir()
    shutil.copy(root / "docs/DECISIONS.md", tmp_path / "docs/DECISIONS.md")
    monkeypatch.setattr(ladder, "ROOT", tmp_path)
    return tmp_path


def _changed(base, **fields):
    new = {**base, **fields}
    new["manifest_id"] = manifest.identity(new)
    return new


def _amend(root, text):
    """Append a line to the Protocol amendments section of the copied decisions document."""
    file = root / "docs/DECISIONS.md"
    doc = file.read_text(encoding="utf-8")
    assert doc.count("## Protocol amendments") == 1
    file.write_text(doc.rstrip("\n") + "\n" + text + "\n", encoding="utf-8")


def test_first_check_writes_the_manifest_and_a_second_returns_it_unchanged(project):
    file = project / "results/manifest.json"
    assert not file.exists()
    first = manifest.check()
    assert file.is_file() and json.loads(file.read_text(encoding="utf-8")) == first
    assert first["history"] == [] and first["manifest_id"] == manifest.current()["manifest_id"] and first["created"]
    before = file.read_bytes()
    assert manifest.check() == first
    assert file.read_bytes() == before
    assert not list(file.parent.glob("*.tmp"))


def test_a_changed_binding_field_is_refused_and_leaves_the_file_alone(project, monkeypatch):
    first = manifest.check()
    file = project / "results/manifest.json"
    before = file.read_bytes()
    for field, value in (("source_hash", "f" * 64), ("code_commit", "a" * 40), ("torch", "0.0.1"),
                         ("data_sha256", "0" * 64), ("protocol_hash", "1" * 64)):
        other = _changed(first, **{field: value})
        monkeypatch.setattr(manifest, "current", lambda other=other: other)
        with pytest.raises(manifest.ManifestMismatch, match=rf"changed: {field}.*Protocol amendments"):
            manifest.check()
        assert file.read_bytes() == before
    assert issubclass(manifest.ManifestMismatch, RuntimeError)


def test_amendment_naming_the_new_id_accepts_it_and_keeps_the_history(project, monkeypatch):
    first = manifest.check()
    other = _changed(first, source_hash="e" * 64)
    monkeypatch.setattr(manifest, "current", lambda: other)
    new_id = other["manifest_id"]
    # None of these amends: no date, an impossible date, another id, or the line is outside the section.
    for text in (f"- manifest `{new_id[:12]}` without a date", f"- 2026-13-45 manifest `{new_id[:12]}`",
                 f"- 2026-12-02 manifest `{'0' * 12}`", f"- 2026-12-02 manifest `{new_id[:11]}`"):
        _amend(project, text)
        with pytest.raises(manifest.ManifestMismatch):
            manifest.check()
    doc = project / "docs/DECISIONS.md"
    doc.write_text("## Other\n\n- 2026-12-02 manifest `" + new_id[:12] + "`\n\n" + doc.read_text(encoding="utf-8"),
                   encoding="utf-8")
    with pytest.raises(manifest.ManifestMismatch):  # a line above the section does not count either
        manifest.check()
    _amend(project, f"- 2026-12-02, manifest `{new_id[:12]}`: source changed after review")
    updated = manifest.check()
    assert updated["manifest_id"] == new_id and updated["source_hash"] == "e" * 64
    assert updated["created"] == first["created"]
    assert updated["history"] == [{k: v for k, v in first.items() if k != "history"}]
    assert json.loads((project / "results/manifest.json").read_text(encoding="utf-8")) == updated
    assert manifest.check() == updated  # now identical: no second history entry
    # Returning to the old manifest is a change again and needs its own amendment line.
    monkeypatch.setattr(manifest, "current", lambda: first)
    with pytest.raises(manifest.ManifestMismatch):
        manifest.check()
    _amend(project, f"- 2026-12-03, manifest `{first['manifest_id'][:12]}`: reverted")
    back = manifest.check()
    assert back["manifest_id"] == first["manifest_id"] and len(back["history"]) == 2


def test_amendment_in_a_later_section_does_not_count(project, monkeypatch):
    first = manifest.check()
    other = _changed(first, python="3.0.0")
    monkeypatch.setattr(manifest, "current", lambda: other)
    doc = project / "docs/DECISIONS.md"
    doc.write_text(doc.read_text(encoding="utf-8") + f"\n## Later notes\n\n- 2026-12-02 `{other['manifest_id'][:12]}`\n",
                   encoding="utf-8")
    with pytest.raises(manifest.ManifestMismatch):
        manifest.check()


# ---- require_clean --------------------------------------------------------------------------


@pytest.mark.parametrize("dirty", [True, "unknown"])
def test_require_clean_refuses_a_dirty_or_unknown_tree(monkeypatch, dirty):
    monkeypatch.setattr(tune, "git_stamp", lambda: dict(git_commit="a" * 40, git_dirty=dirty))
    with pytest.raises(manifest.DirtyTree, match="git_dirty"):
        manifest.require_clean()
    assert issubclass(manifest.DirtyTree, RuntimeError)


def test_require_clean_passes_a_clean_tree(monkeypatch):
    stamp = dict(git_commit="a" * 40, git_dirty=False)
    monkeypatch.setattr(tune, "git_stamp", lambda: stamp)
    assert manifest.require_clean() == stamp


def test_require_clean_uses_the_real_stamp_without_git(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")
    monkeypatch.setattr(tune.subprocess, "check_output", missing)
    with pytest.raises(manifest.DirtyTree, match="'unknown'"):
        manifest.require_clean()


def test_amendment_pattern_is_the_documented_section():
    # The real document must have the section the check reads (a regression guard for a renamed heading).
    doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert re.search(r"^## Protocol amendments\s*$", doc, re.M)


# ---- results without a manifest (R04) -------------------------------------------------------


@pytest.mark.parametrize("relative", ["trials.csv", "ladder.csv", "L1/selection.json"])
def test_missing_manifest_with_real_results_is_refused_and_nothing_is_written(project, relative):
    results = project / "results"
    (results / relative).parent.mkdir(parents=True, exist_ok=True)
    (results / relative).write_text("x", encoding="utf-8")
    assert manifest.existing_results() == [f"results/{relative}"]
    with pytest.raises(manifest.ManifestMismatch, match="missing but real results exist.*" + re.escape(relative)):
        manifest.check()
    assert not (results / "manifest.json").exists()
    assert sorted(p.relative_to(results).as_posix() for p in results.rglob("*") if p.is_file()) == [relative]


def test_missing_manifest_with_results_is_written_after_a_dated_amendment_naming_the_id(project):
    (project / "results/L1").mkdir(parents=True)
    (project / "results/L1/selection.json").write_text("{}", encoding="utf-8")
    (project / "results/trials.csv").write_text("x", encoding="utf-8")
    now_id = manifest.current()["manifest_id"]
    for text in (f"- manifest `{now_id[:12]}` without a date", f"- 2026-12-02 manifest `{'0' * 12}`"):
        _amend(project, text)  # no date / another id: still refused
        with pytest.raises(manifest.ManifestMismatch):
            manifest.check()
        assert not (project / "results/manifest.json").exists()
    _amend(project, f"- 2026-12-02, manifest `{now_id[:12]}`: results predate the manifest")
    written = manifest.check()
    assert written["manifest_id"] == now_id and written["history"] == []
    assert json.loads((project / "results/manifest.json").read_text(encoding="utf-8")) == written


def test_dry_run_results_do_not_count_as_real_results(project):
    dry = project / "results/dryrun"
    (dry / "L1").mkdir(parents=True)
    (dry / "L1/selection.json").write_text("{}", encoding="utf-8")
    (dry / "trials.csv").write_text("x", encoding="utf-8")
    (project / "results/L1").mkdir()  # an empty step directory is no result either
    assert manifest.existing_results() == []
    written = manifest.check()
    assert written["history"] == [] and (project / "results/manifest.json").is_file()


# ---- the gate on a direct run_step call (R05) -----------------------------------------------


@pytest.mark.real_gate
def test_run_step_called_directly_on_a_dirty_tree_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "git_stamp", lambda *a, **k: dict(git_commit="a" * 40, git_dirty=True))
    monkeypatch.setattr(tune, "_context", lambda *a, **k: pytest.fail("reached the run"))
    with pytest.raises(manifest.DirtyTree, match="git_dirty"):
        tune.run_step("L1", workers=1)
    results = tmp_path / "results"
    assert not results.exists() or not [p for p in results.rglob("*") if p.is_file()]


@pytest.mark.real_gate
def test_dry_run_is_not_gated_by_a_dirty_tree(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    monkeypatch.setattr(tune, "git_stamp", lambda *a, **k: dict(git_commit="a" * 40, git_dirty=True))
    selected = tune.run_step("L0", workers=1, dry_run=True)
    assert selected["step"] == "L0"
    assert (tmp_path / "results/dryrun/L0/selection.json").is_file()
    assert not (tmp_path / "results/manifest.json").exists() and not (tmp_path / "results/L0").exists()


@pytest.mark.real_gate
@pytest.mark.parametrize("case", ["superseded", "unamended"])
def test_run_step_called_directly_checks_the_protocol_hash_before_anything_is_written(tmp_path, monkeypatch, case):
    toy_project(tmp_path, monkeypatch)
    digest = tune.protocol_hash(tmp_path / "configs/protocol.yaml")
    doc = tmp_path / "docs/DECISIONS.md"
    if case == "unamended":
        text = doc.read_text(encoding="utf-8")
        assert digest[:12] in text
        doc.write_text(text.replace(digest[:12], "0" * 12), encoding="utf-8")  # no entry names this protocol
    else:
        head, marker, rest = doc.read_text(encoding="utf-8").partition("## Protocol amendments\n")
        doc.write_text(f"{head}{marker}\n- 2026-12-03 newer protocol abcdefabcdef, supersedes `{digest[:12]}`\n{rest}",
                       encoding="utf-8")
    monkeypatch.setattr(tune, "git_stamp", lambda *a, **k: dict(git_commit="a" * 40, git_dirty=False))  # clean tree
    monkeypatch.setattr(tune, "_context", lambda *a, **k: pytest.fail("reached the run"))
    with pytest.raises(tune.ProtocolChanged, match=digest[:12]):
        tune.run_step("L1", workers=1)
    results = tmp_path / "results"
    assert not (results / "manifest.json").exists()
    assert not results.exists() or not [p for p in results.rglob("*") if p.is_file()]


@pytest.mark.real_gate
def test_the_gate_checks_the_protocol_hash_first(tmp_path, monkeypatch):
    toy_project(tmp_path, monkeypatch)
    order = []
    monkeypatch.setattr(tune, "check_protocol_guard", lambda: order.append("guard"))
    monkeypatch.setattr(manifest, "require_clean", lambda: order.append("clean") or {})
    monkeypatch.setattr(manifest, "check", lambda: order.append("check") or {"ok": True})
    assert manifest.gate() == {"ok": True} and order == ["guard", "clean", "check"]


# ---- every real result file is covered by the manifest rule (C3) ------------------------------


@pytest.mark.parametrize("relative", ["final/LOCK", "L1/fold_table.csv", "L2/figures/fold.png", "notes.txt"])
def test_any_real_result_file_alone_refuses_a_missing_manifest(project, relative):
    results = project / "results"
    (results / relative).parent.mkdir(parents=True, exist_ok=True)
    (results / relative).write_text("x", encoding="utf-8")
    assert manifest.existing_results() == [f"results/{relative}"]
    with pytest.raises(manifest.ManifestMismatch, match="missing but real results exist.*" + re.escape(relative)):
        manifest.check()
    assert not (results / "manifest.json").exists()


@pytest.mark.parametrize("relative", ["dryrun/L1/fold_table.csv", "dryrun/trials.csv", "dryrun/final/LOCK",
                                      "manifest.json.tmp", "manifest.json"])
def test_dry_run_files_and_the_manifest_itself_are_not_real_results(project, relative):
    results = project / "results"
    (results / relative).parent.mkdir(parents=True, exist_ok=True)
    (results / relative).write_text("x", encoding="utf-8")
    assert manifest.existing_results() == []


def test_existing_results_lists_real_files_only(project):
    results = project / "results"
    for relative in ("trials.csv", "final/LOCK", "L1/fold_table.csv", "dryrun/L1/selection.json", "manifest.json.tmp"):
        (results / relative).parent.mkdir(parents=True, exist_ok=True)
        (results / relative).write_text("x", encoding="utf-8")
    assert sorted(manifest.existing_results()) == ["results/L1/fold_table.csv", "results/final/LOCK", "results/trials.csv"]
