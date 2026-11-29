"""Written draft and timing-only feasibility preserve Study 1 v1.1."""

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from integration.test_polish_reproduction import (
    DECISIONS,
    INVENTORY,
    Pin,
    assert_documented_blob,
    check_release_inventory,
    git,
    git_records,
    index_entries,
    tree_entries,
)

from aatc.study2.seal import digest

pytestmark = pytest.mark.integration


def estimator():
    spec = importlib.util.spec_from_file_location(
        "study2_feasibility", "scripts/study2_feasibility.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_hand_scheduling_and_architecture_counts():
    module = estimator()
    # Registered-order greedy assignment: [3,2] then 2 joins second slot -> max(3,4)=4.
    assert module.makespan([3.0, 2.0, 2.0], 2) == 4.0
    assert module.makespan([3.0, 2.0, 2.0], 1) == 7.0
    assert module.parameter_counts(35, 3) == dict(
        linear=108, mlp=1251, transformer=12771, linear_flat=6303
    )
    assert module.parameter_counts(39, 4) == dict(
        linear=160, mlp=1412, transformer=12932, linear_flat=9364
    )


def test_draft_and_runtime_sources_are_fixed_without_research_outputs():
    draft = yaml.safe_load(Path("configs/study2/protocol.yaml").read_text("utf-8"))
    historical = yaml.safe_load(
        subprocess.check_output(["git", "show", "19d0556:configs/study2/protocol.yaml"])
    )
    assert historical["frozen"] is False
    assert draft["frozen"] == (draft["status"] == "frozen-D066")
    if draft["frozen"]:
        assert Path("configs/study2/protocol.lock").read_text("utf-8").strip() == digest(
            Path("configs/study2/protocol.yaml")
        )
        assert draft["calibration"]["selected_A1a"] is not None
        assert draft["calibration"]["fixed_lambda"] == 0.5
        assert draft["execution"]["variants"] == ["A1a"]
    assert draft["runtime"]["forecaster_prefix_window_overhead"] == 21 + 59 + 5
    assert draft["study1_protocol_sha256"] == digest(Path("configs/protocol.yaml"))
    assert draft["secondary"]["family_size"] == 26
    evidence = json.loads(Path("docs/study2/feasibility.json").read_text("utf-8"))
    for name, expected in evidence["input_sha256"].items():
        if name == "configs/study2/protocol.yaml":
            raw = subprocess.check_output(["git", "show", f"19d0556:{name}"])
            assert hashlib.sha256(raw).hexdigest() == expected
        else:
            assert digest(Path(name)) == expected
    assert {row["variant"] for row in evidence["estimates"]} == {
        "A1a",
        "A1b",
        "A1c",
        "K_full_per_market",
        "K_reduced_per_market",
    }
    assert all(
        row["hours"] > 10
        for row in evidence["estimates"]
        if row["ram_scenario"] == "historical_T10_RAM"
    )
    source = Path("scripts/study2_feasibility.py").read_text("utf-8")
    assert (
        "read_parquet" not in source
        and "results/final" not in source
        and "results/runs" not in source
    )
    assert not any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id in {"train_model", "fit_static", "fit_har"}
        for n in ast.walk(ast.parse(source))
    )
    protocol = Path("docs/study2/PROTOCOL.md").read_text("utf-8")
    for phrase in (
        "designed after seeing Study 1",
        "weaker",
        "decisive",
        "Holm",
        "No warm starts",
        "training end",
        "No universe-specific",
        "not authorized",
    ):
        assert phrase in protocol


# A later edit needs a new decision entry and a new approved blob.
POLISH_TEST = "tests/integration/test_polish_reproduction.py"
DOCUMENTED_AFTER_V1_1: dict[str, Pin] = {
    POLISH_TEST: ("D-130", DECISIONS, "42487f40543edfc820b550e80925a41edf7be287"),
    "tests/conftest.py": ("D-130", DECISIONS, "6360d24a2c87f51f5ef57f90cdaf269bdef8e8ea"),
}


# D-098: the Study 1 and Study 2 evidence directories take no NEW files either. Each directory is
# compared with the commit that froze it: v1.1 for Study 1 and the release folders locked in
# docs/release_v1_1.json, v2.0 (D-095) for results/study2. Documented additions name their decision.
V1_1_COMMIT = "561e09c631da8a652f7f1fa17189fbe9f050de0c"
V2_0_COMMIT = "c8a569b8c1d5d804b937da54493bb97a6bcc54ba"
EVIDENCE_DIRS = {
    V1_1_COMMIT: (
        "results/calibration",
        "results/controls",
        "results/dev",
        "results/final",
        ":(glob)results/study1*/**",
        ":(glob)results/study1*",
        "data/snapshot",
        "notebooks",
        "docs/presentation",
    ),
    V2_0_COMMIT: ("results/study2",),
}
DOCUMENTED_ADDITIONS: dict[str, Pin] = {
    "results/study2/primary_complete.json": (
        "D-099",
        DECISIONS,
        "fd66d8e073acab03e8b37a3616cd08fab4af28a4",
    ),
}
# Ignored runtime directories are exempt as a whole because they are never repository contents.
# R8 runtime outputs. A trailing slash permits descendants; a filename permits only itself.
IGNORED_RUNTIME_PREFIXES = (
    "results/study2/runs/",
    "results/study2/staging/",
    "results/study2/evaluation/.uv-cache/",
    "results/study2/runtime-D066.json",
    "results/study2/K-data-check.json",
)


def added_to_evidence(base: str, dirs: tuple[str, ...], cwd: Path) -> list[str]:
    """Collect additions independently in HEAD, the index and the working tree."""
    added = set()
    diff = (
        "diff",
        "-z",
        "--name-only",
        "--no-renames",
        "--ignore-submodules=none",
        "--diff-filter=A",
    )
    for revisions in ((base, "HEAD"), ("--cached", base), (base,)):
        added.update(git_records(cwd, *diff, *revisions, "--", *dirs))
    others = ("ls-files", "-z", "-o", "--exclude-standard")
    added.update(git_records(cwd, *others, "--", *dirs))
    for name in git_records(cwd, *others, "-i", "--", *dirs):
        allowed = any(
            name.startswith(prefix) if prefix.endswith("/") else name == prefix
            for prefix in IGNORED_RUNTIME_PREFIXES
        )
        path = cwd / name
        if not allowed or path.is_symlink() or not path.is_file():
            added.add(name)
    return sorted(added)


def check_evidence_additions(repo: Path, base: str, dirs: tuple[str, ...]) -> None:
    added = added_to_evidence(base, dirs, cwd=repo)
    undocumented = [name for name in added if name not in DOCUMENTED_ADDITIONS]
    assert not undocumented, undocumented
    for name in added:
        pin = DOCUMENTED_ADDITIONS[name]
        assert_documented_blob(repo, name, pin, repo / pin[1])
        # Only the regular, non-executable receipt is approved, including its tracked mode.
        expected = ("100644", pin[2])
        assert tree_entries(repo, "HEAD", (name,)).get(name) == expected, name
        assert index_entries(repo, (name,)).get(name) == expected, name
        assert not git_records(repo, "diff", "--name-only", "-z", "--", name), name


def test_no_new_files_in_study1_and_study2_evidence_directories():
    repo = Path.cwd()
    for base, dirs in EVIDENCE_DIRS.items():
        git(repo, "merge-base", "--is-ancestor", base, "HEAD")
        check_evidence_additions(repo, base, dirs)


@pytest.fixture
def scratch_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """tmp_path for a throw-away git repo; git objects are read-only, so Windows needs a chmod."""

    def make_writable(function, path, _error):
        Path(path).chmod(stat.S_IWRITE)
        function(path)

    monkeypatch.setenv("GUARD_SCRATCH_REPO", str(tmp_path))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    try:
        git(tmp_path, "init", "-q")
        git(tmp_path, "config", "user.email", "test@example.invalid")
        git(tmp_path, "config", "user.name", "test")
        (tmp_path / "results/final").mkdir(parents=True)
        (tmp_path / "results/final/old.csv").write_bytes(b"a\n")
        git(tmp_path, "add", ".")
        git(tmp_path, "commit", "-q", "-m", "base")
        yield tmp_path
    finally:
        if (tmp_path / ".git").exists():
            shutil.rmtree(tmp_path / ".git", onexc=make_writable)


@pytest.mark.parametrize("case", ["mention", "deny", "exact", "duplicate", "wrong_blob"])
def test_decision_authorization_line(scratch_repo: Path, case: str) -> None:
    name = "results/final/old.csv"
    oid = git(scratch_repo, "hash-object", name).strip().decode("ascii")
    line = f"- authorizes `{name}` at blob `{oid}`"
    content = {
        "mention": f"Mentions `{name}`.",
        "deny": f"- denies `{name}` at blob `{oid}`",
        "exact": line,
        "duplicate": line + "\n**D-098 Duplicate**\n" + line,
        "wrong_blob": f"- authorizes `{name}` at blob `{'0' * 40}`",
    }[case]
    decision = scratch_repo / "decision.md"
    decision.write_text(f"**D-098 Decision**\n{content}\n", encoding="utf-8")
    pin = ("D-098", "decision.md", oid)
    if case == "exact":
        assert_documented_blob(scratch_repo, name, pin, decision)
    else:
        with pytest.raises(AssertionError):
            assert_documented_blob(scratch_repo, name, pin, decision)


def test_a_new_file_in_an_evidence_directory_is_detected(scratch_repo: Path):
    tmp_path = scratch_repo

    base = git(tmp_path, "rev-parse", "HEAD").strip().decode("ascii")
    dirs = EVIDENCE_DIRS[V1_1_COMMIT]
    assert added_to_evidence(base, dirs, cwd=tmp_path) == []
    (tmp_path / "results/final/new.csv").write_text("b\n", "utf-8")  # untracked
    assert added_to_evidence(base, dirs, cwd=tmp_path) == ["results/final/new.csv"]
    git(tmp_path, "add", "results/final/new.csv")  # staged
    assert added_to_evidence(base, dirs, cwd=tmp_path) == ["results/final/new.csv"]
    git(tmp_path, "commit", "-q", "-m", "add")  # committed
    assert added_to_evidence(base, dirs, cwd=tmp_path) == ["results/final/new.csv"]
    # Study 5 may add files elsewhere; they are not evidence directories.
    (tmp_path / "results/study5").mkdir()
    (tmp_path / "results/study5/run.json").write_text("{}", "utf-8")
    (tmp_path / "src/aatc/study5").mkdir(parents=True)
    (tmp_path / "src/aatc/study5/data.py").write_text("x = 1\n", "utf-8")
    assert added_to_evidence(base, dirs, cwd=tmp_path) == ["results/final/new.csv"]
    # The Study 2 directory is checked against its own baseline.
    (tmp_path / "results/study2").mkdir()
    (tmp_path / "results/study2/extra.json").write_text("{}", "utf-8")
    assert added_to_evidence(base, EVIDENCE_DIRS[V2_0_COMMIT], cwd=tmp_path) == [
        "results/study2/extra.json"
    ]


@pytest.mark.parametrize("directory", ["study1", "study1-extra", "study10"])
def test_study1_prefix_additions_are_detected(scratch_repo: Path, directory: str):
    base = git(scratch_repo, "rev-parse", "HEAD").strip().decode("ascii")
    name = f"results/{directory}/new.csv"
    path = scratch_repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic\n")
    dirs = EVIDENCE_DIRS[V1_1_COMMIT]
    assert added_to_evidence(base, dirs, scratch_repo) == [name]
    git(scratch_repo, "add", "--", name)
    assert added_to_evidence(base, dirs, scratch_repo) == [name]
    git(scratch_repo, "commit", "-q", "-m", "synthetic evidence addition")
    assert added_to_evidence(base, dirs, scratch_repo) == [name]


def test_study1_prefix_file_addition_is_detected(scratch_repo: Path):
    base = git(scratch_repo, "rev-parse", "HEAD").strip().decode("ascii")
    dirs = EVIDENCE_DIRS[V1_1_COMMIT]
    name = "results/study1-extra.json"
    (scratch_repo / name).write_bytes(b"{}\n")
    assert added_to_evidence(base, dirs, scratch_repo) == [name]
    git(scratch_repo, "add", "--", name)
    assert added_to_evidence(base, dirs, scratch_repo) == [name]
    git(scratch_repo, "commit", "-q", "-m", "synthetic evidence addition")
    assert added_to_evidence(base, dirs, scratch_repo) == [name]


STUDY1_PATHS = (
    "configs/protocol.yaml",
    "configs/protocol.lock",
    "docs/PROTOCOL.md",
    "data/snapshot",
    "results",
    "src",
    "tests",
)
EXCLUDED_DIRS = ("results/study2", "results/study5", "src/aatc/study2", "tests/study2")


def changed_existing_files(repo: Path, base: str) -> list[str]:
    # ls-tree has no exclude pathspec. Filter its baseline by the same exact directories.
    paths = (*STUDY1_PATHS, *(f":!{directory}" for directory in EXCLUDED_DIRS))
    baseline = {
        name: entry
        for name, entry in tree_entries(repo, base, STUDY1_PATHS).items()
        if not any(name == d or name.startswith(d + "/") for d in EXCLUDED_DIRS)
    }
    head = tree_entries(repo, "HEAD", STUDY1_PATHS)
    index = index_entries(repo, paths)
    diff = ("diff", "--name-only", "-z", "--no-renames", base, "--", *paths)
    changed = baseline.keys() & set(git_records(repo, *diff))
    for name, entry in baseline.items():
        if name not in DOCUMENTED_AFTER_V1_1:
            if head.get(name) != entry or index.get(name) != entry:
                changed.add(name)
            continue

        pin = DOCUMENTED_AFTER_V1_1[name]
        assert_documented_blob(repo, name, pin, repo / pin[1])
        allowed = {(entry[0], pin[2])}
        # A content exception never authorizes a deletion, a type change or an executable bit.
        raw = git_records(repo, "diff", "--raw", "-z", "--no-renames", base, "--", name)
        if (not raw or raw[0].split(" ", 2)[1] == entry[0]) and (
            head.get(name) in allowed and index.get(name) in allowed
        ):
            changed.discard(name)
        else:
            changed.add(name)
    return sorted(changed)


def test_study1_protocol_results_sources_and_tests_have_no_diff():
    repo = Path.cwd()
    assert git(repo, "rev-parse", "v1.1").strip().decode("ascii") == V1_1_COMMIT
    assert changed_existing_files(repo, "v1.1") == []


def test_staged_addition_removed_from_disk_is_detected(scratch_repo: Path) -> None:
    name = "results/final/staged only.csv"
    path = scratch_repo / name
    path.write_bytes(b"b\n")
    git(scratch_repo, "add", "--", name)
    path.unlink()
    assert added_to_evidence("HEAD", EVIDENCE_DIRS[V1_1_COMMIT], scratch_repo) == [name]


@pytest.mark.parametrize(
    ("mode", "source"), [("120000", "HEAD:results/final/old.csv"), ("160000", "HEAD")]
)
def test_link_addition_in_evidence_is_detected(scratch_repo: Path, mode: str, source: str) -> None:
    # Construct the index entry directly, including on Windows without symlink privileges.
    name = "results/final/link"
    oid = git(scratch_repo, "rev-parse", source).strip().decode("ascii")
    git(scratch_repo, "update-index", "--add", "--cacheinfo", f"{mode},{oid},{name}")
    assert added_to_evidence("HEAD", EVIDENCE_DIRS[V1_1_COMMIT], scratch_repo) == [name]


@pytest.mark.parametrize("commit", [False, True], ids=["index", "HEAD"])
def test_change_restored_only_on_disk_is_detected(scratch_repo: Path, commit: bool) -> None:
    name = "results/final/old.csv"
    path = scratch_repo / name
    path.write_bytes(b"changed\n")
    git(scratch_repo, "add", "--", name)
    base = "HEAD"
    if commit:
        git(scratch_repo, "commit", "-qm", "change")
        base = "HEAD^"
        # Restore the index as well, so only HEAD contains the change.
        git(scratch_repo, "restore", "--source", base, "--staged", "--", name)
    git(scratch_repo, "restore", "--source", base, "--worktree", "--", name)
    assert changed_existing_files(scratch_repo, base) == [name]


def test_ignored_evidence_requires_a_runtime_prefix(scratch_repo: Path) -> None:
    (scratch_repo / ".gitignore").write_bytes(b"*.json\n")
    study2 = scratch_repo / "results/study2"
    (study2 / "runs").mkdir(parents=True)
    for name in (
        "extra.json",
        "runs/output.json",
        "runtime-D066.json",
        "runtime-D066.json.copy.json",
    ):
        (study2 / name).write_bytes(b"{}")
    assert added_to_evidence("HEAD", EVIDENCE_DIRS[V2_0_COMMIT], scratch_repo) == [
        "results/study2/extra.json",
        "results/study2/runtime-D066.json.copy.json",
    ]


def test_removed_release_inventory_entry_is_detected(scratch_repo: Path) -> None:
    name = "results/final/old.csv"
    expected = hashlib.sha256((scratch_repo / name).read_bytes()).hexdigest()
    inventory = scratch_repo / INVENTORY
    inventory.parent.mkdir()
    inventory.write_bytes(json.dumps({"sha256": {name: expected}}).encode())
    git(scratch_repo, "add", "--", INVENTORY)
    git(scratch_repo, "commit", "-qm", "inventory")
    check_release_inventory(scratch_repo, "HEAD")
    inventory.write_bytes(b'{"sha256": {}}')
    with pytest.raises(AssertionError, match="docs/release_v1_1"):
        check_release_inventory(scratch_repo, "HEAD")


def test_acquisition_hashes_without_loading_observations():
    for group in ("risk", "primary_global", "breadth", "french", "sealed_k"):
        directory = Path("data/study2") / group
        metadata = json.loads((directory / "manifest.json").read_text("utf-8"))
        for name, record in metadata["files"].items():
            assert digest(directory / name) == record["sha256"]
            assert set(record) == {"ticker", "rows", "first_date", "last_date", "sha256"}


def test_revision_runtime_method_counts_and_reduction_without_outcomes():
    module = estimator()
    assert module.forecaster_macs(5, 32, 60) == 60 * 4 * 32 * 37 + 32
    assert module.parameter_counts(45, 4) == dict(
        linear=184, mlp=1604, transformer=13124, linear_flat=10804
    )
    evidence = json.loads(Path("docs/study2/feasibility.json").read_text("utf-8"))
    assert evidence["forecaster"]["parameter_count"] == 5025
    for row in evidence["forecaster"]["estimates"]:
        assert row["annual_fits"] == 22 and row["cold_fits"] == 217
        assert row["cold_repeated_prefix_hours"] > row["annual_feature_bank_hours"]
        assert row["annual_feature_bank_hours"] > row["real_14_fold_forecaster_hours"]
    decision = evidence["confirmation_runtime_decision"]
    assert decision["full_three_market_controller_hours"] > 10
    assert decision["selected_models"] == ["linear", "transformer"]
    assert decision["selected_seeds"] == list(range(5))
