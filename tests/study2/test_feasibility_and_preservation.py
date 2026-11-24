"""Written draft and timing-only feasibility preserve Study 1 v1.1."""

import ast
import hashlib
import importlib.util
import json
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
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "v1.1", "--", *paths], text=True
    ).strip()
    assert not changed, changed
    assert subprocess.check_output(["git", "rev-parse", "v1.1"], text=True).strip() == (
        "561e09c631da8a652f7f1fa17189fbe9f050de0c"
    )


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
