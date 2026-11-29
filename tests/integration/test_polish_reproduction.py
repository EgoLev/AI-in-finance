"""Release packaging and README claims reuse artifact values; no fits or network."""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import nbformat
import pandas as pd
import pytest

pytestmark = pytest.mark.integration


def test_readme_main_table_matches_artifacts():
    text = Path("README.md").read_text("utf-8")
    table = pd.read_csv("results/final/posthoc/benchmarks.csv")
    for row in table.itertuples():
        assert f"| {row.sharpe:.4f} | {row.ceq * 100:.3f}% | {row.cagr * 100:.3f}% |" in text
    assert "report-only" in text and "--from-snapshot" in text
    assert "Post-hoc exploratory (not pre-registered)" in text


def test_reproduction_verifies_supplemental_inventories_and_no_execution_times():
    spec = importlib.util.spec_from_file_location("reproduce", "scripts/reproduce.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_final()
    notebook = nbformat.read("notebooks/report.ipynb", as_version=4)
    assert all("execution" not in c.metadata for c in notebook.cells)


def test_archived_fresh_clone_completed_offline_and_was_removed():
    record = json.loads(Path("results/final/posthoc/fresh_clone.json").read_text("utf-8"))
    assert record["success"] and record["clone_removed"]
    assert not record["raw_runs_present_in_clone"]
    assert all(c["returncode"] == 0 for c in record["commands"])
    assert "--offline" in record["commands"][1]["argv"]
    assert "--offline" in record["commands"][2]["argv"]
    assert not Path(".repro_check").exists()


DECISIONS = "docs/course/DECISIONS.md"
INVENTORY = "docs/release_v1_1.json"
type Pin = tuple[str, str, str]  # decision, canonical decision file, approved blob
type Entry = tuple[str, str]  # mode, object id

# A later edit needs a new decision entry and a new approved blob.
DOCUMENTED_AFTER_V1_1: dict[str, Pin] = {
    "README.md": ("D-124", DECISIONS, "252380f27acd6374cad723c1390e90155dbc7349"),
}


def git(repo: Path, *args: str) -> bytes:
    options = []
    if os.environ.get("GUARD_SCRATCH_REPO") == str(repo):
        options = ["-c", "commit.gpgsign=false", "-c", f"core.hooksPath={os.devnull}"]
    return subprocess.check_output(["git", *options, *args], cwd=repo)


def git_records(repo: Path, *args: str) -> list[str]:
    raw = git(repo, *args)
    if not raw:
        return []
    assert raw.endswith(b"\0")
    return raw[:-1].decode("utf-8", errors="surrogateescape").split("\0")


def tree_entries(repo: Path, revision: str, paths: tuple[str, ...]) -> dict[str, Entry]:
    entries = {}
    for record in git_records(repo, "ls-tree", "-r", "-z", revision, "--", *paths):
        metadata, name = record.split("\t", 1)
        mode, _, oid = metadata.split(" ", 2)
        entries[name] = (mode, oid)
    return entries


def index_entries(repo: Path, paths: tuple[str, ...]) -> dict[str, Entry]:
    entries = {}
    for record in git_records(repo, "ls-files", "-s", "-z", "--", *paths):
        metadata, name = record.split("\t", 1)
        mode, oid, stage = metadata.split(" ", 2)
        # A conflicted path has no stage-zero entry and cannot match any release entry.
        entries[name] = (mode, oid) if stage == "0" else (mode, "unmerged")
    return entries


def assert_documented_blob(repo: Path, name: str, pin: Pin, decision_path: Path) -> None:
    decision, decision_file, oid = pin
    text = decision_path.read_text("utf-8")
    sections = re.split(r"(?=^\*\*D-\d+ )", text, flags=re.MULTILINE)
    matches = [section for section in sections if section.startswith(f"**{decision} ")]
    assert len(matches) == 1, f"expected one {decision} heading in {decision_file}"
    assert f"- authorizes `{name}` at blob `{oid}`" in matches[0].splitlines(), name
    assert (repo / name).is_file() and not (repo / name).is_symlink(), name
    assert git(repo, "hash-object", "--", name).rstrip(b"\n") == oid.encode("ascii"), name


def check_release_inventory(repo: Path, base: str) -> None:
    tagged = git(repo, "show", f"{base}:{INVENTORY}")
    # Working copies may use CRLF, so compare inventory text with LF normalization.
    assert (repo / INVENTORY).read_bytes().replace(b"\r\n", b"\n") == tagged.replace(
        b"\r\n", b"\n"
    ), INVENTORY
    inventory = json.loads(tagged)
    paths = (INVENTORY, *inventory["sha256"])
    baseline = tree_entries(repo, base, paths)
    head = tree_entries(repo, "HEAD", paths)
    index = index_entries(repo, paths)
    changed = set(
        git_records(repo, "diff", "--name-only", "-z", "--no-renames", base, "--", *paths)
    )
    changed.difference_update(DOCUMENTED_AFTER_V1_1)
    for name in paths:
        mode, oid = baseline[name]
        if name in DOCUMENTED_AFTER_V1_1:
            pin = DOCUMENTED_AFTER_V1_1[name]
            assert_documented_blob(repo, name, pin, repo / pin[1])
            oid = pin[2]
            # The approved blob may differ from base. Still detect a working-tree mode change.
            changed.update(git_records(repo, "diff", "--name-only", "-z", "--", name))
        if head.get(name) != (mode, oid) or index.get(name) != (mode, oid):
            changed.add(name)
        if (repo / name).is_symlink():
            changed.add(name)
    for name, expected in inventory["sha256"].items():
        at_tag = git(repo, "show", f"{base}:{name}")
        assert hashlib.sha256(at_tag).hexdigest() == expected, f"lock differs from {base}: {name}"
        if name not in DOCUMENTED_AFTER_V1_1 and (
            not (repo / name).is_file()
            or hashlib.sha256((repo / name).read_bytes()).hexdigest() != expected
        ):
            changed.add(name)
    assert not changed, sorted(changed)


def test_release_export_inventory():
    check_release_inventory(Path.cwd(), "v1.1")
