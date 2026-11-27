"""Written draft and timing-only feasibility preserve Study 1 v1.1."""

import ast
import hashlib
import importlib.util
import json
import shutil
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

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
        subprocess.check_output(["git", "show", "19d0556:configs/study2/protocol.yaml"], text=True)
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


# D-098 (docs/course/DECISIONS.md): Study 1 files that existed at v1.1 and were changed later, each
# with the decision that names the file. The v1.1 test of the release inventory is the only one.
DOCUMENTED_AFTER_V1_1 = {"tests/integration/test_polish_reproduction.py": "D-098"}


def decision_paragraph(decision: str) -> str:
    for path in Path("docs").rglob("DECISIONS.md"):
        text = path.read_text("utf-8")
        start = text.find(f"**{decision} ")
        if start != -1:
            end = text.find("\n\n**D-", start)
            return text[start : end if end != -1 else None]
    raise AssertionError(f"{decision} is not recorded in any DECISIONS.md")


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
        "results/study1*",
        "notebooks",
        "docs/presentation",
    ),
    V2_0_COMMIT: ("results/study2",),
}
DOCUMENTED_ADDITIONS = {"results/study2/primary_complete.json": "D-099"}


def added_to_evidence(base: str, dirs: tuple[str, ...], cwd: Path | None = None) -> list[str]:
    """Files added (staged, committed or untracked) under `dirs` relative to commit `base`."""

    def names(*args: str) -> set[str]:
        out = subprocess.check_output(["git", *args], cwd=cwd, text=True)
        return {name for name in out.split("\0") if name}

    tracked = names(
        "diff", "-z", "--name-only", "--no-renames", "--diff-filter=A", base, "--", *dirs
    )
    untracked = names("ls-files", "-z", "--others", "--exclude-standard", "--", *dirs)
    return sorted(tracked | untracked)


def test_no_new_files_in_study1_and_study2_evidence_directories():
    for base, dirs in EVIDENCE_DIRS.items():
        subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], check=True)
        added = added_to_evidence(base, dirs)
        undocumented = [name for name in added if name not in DOCUMENTED_ADDITIONS]
        assert not undocumented, undocumented
        for name in added:
            assert name in decision_paragraph(DOCUMENTED_ADDITIONS[name]), name


@pytest.fixture
def scratch_repo(tmp_path):
    """tmp_path for a throw-away git repo; git objects are read-only, so Windows needs a chmod."""
    yield tmp_path

    def make_writable(function, path, _error):
        Path(path).chmod(stat.S_IWRITE)
        function(path)

    shutil.rmtree(tmp_path / ".git", onexc=make_writable)


def test_a_new_file_in_an_evidence_directory_is_detected(scratch_repo):
    tmp_path = scratch_repo

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    (tmp_path / "results/final").mkdir(parents=True)
    (tmp_path / "results/final/old.csv").write_text("a\n", "utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    base = subprocess.check_output(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True
    ).strip()
    dirs = EVIDENCE_DIRS[V1_1_COMMIT]
    assert added_to_evidence(base, dirs, cwd=tmp_path) == []
    (tmp_path / "results/final/new.csv").write_text("b\n", "utf-8")  # untracked
    assert added_to_evidence(base, dirs, cwd=tmp_path) == ["results/final/new.csv"]
    git("add", "results/final/new.csv")  # staged
    assert added_to_evidence(base, dirs, cwd=tmp_path) == ["results/final/new.csv"]
    git("commit", "-q", "-m", "add")  # committed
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


def test_study1_protocol_results_sources_and_tests_have_no_diff():
    paths = [
        "configs/protocol.yaml",
        "configs/protocol.lock",
        "docs/PROTOCOL.md",
        "data/snapshot",
        "results",
        ":!results/study2",
        ":!results/study5",
        "src",
        ":!src/aatc/study2",
        "tests",
        ":!tests/study2",
    ]
    # D-098: every file that existed at v1.1 must be unchanged (no modify, delete, rename or type
    # change) unless a decision names it (DOCUMENTED_AFTER_V1_1); files ADDED after v1.1 (A) are
    # allowed, e.g. tests/integration/test_final_claims.py.
    diff = ["git", "diff", "--name-only", "--no-renames", "--diff-filter=MDTUXB", "v1.1"]
    changed = subprocess.check_output([*diff, "--", *paths], text=True).split()
    undocumented = [name for name in changed if name not in DOCUMENTED_AFTER_V1_1]
    assert not undocumented, undocumented
    for name in changed:
        assert name in decision_paragraph(DOCUMENTED_AFTER_V1_1[name]), name
    assert subprocess.check_output(["git", "rev-parse", "v1.1"], text=True).strip() == (V1_1_COMMIT)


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
