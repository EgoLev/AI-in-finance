"""Audit final artifact consistency after the required full suite; never fit or re-evaluate."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def review() -> dict:
    """Compare published tables/provenance only, without regenerating any research result."""
    final = ROOT / "results/final"
    primary = json.loads((final / "primary.json").read_text("utf-8"))
    robustness = json.loads((final / "robustness.json").read_text("utf-8"))
    assert primary["hard_stop_4_passed"] and robustness["hard_stop_4_passed"]
    ladder = pd.read_csv(final / "ladder.csv").set_index("policy")
    costs = pd.read_csv(final / "cost_sensitivity.csv")
    for bps, sign in ((2, 1), (10, -1)):
        rows = costs[costs.bps == bps].set_index("policy")
        assert len(rows) == 52
        assert (sign * (rows.cagr - ladder.loc[rows.index, "cagr"]) >= 0).all()
    weekdays = pd.read_csv(final / "weekdays.csv")
    assert weekdays.groupby("weekday").size().to_dict() == dict.fromkeys(range(5), 8)
    friday = weekdays[weekdays.weekday == 4].set_index("policy")
    np.testing.assert_allclose(
        friday.sharpe, ladder.loc[friday.index, "sharpe"], atol=1e-12, rtol=0
    )
    allocations = pd.read_csv(final / "allocations.csv")
    exposures = pd.read_csv(final / "exposures.csv")
    np.testing.assert_allclose(allocations[["A", "B", "C"]].sum(axis=1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        exposures[["SPY", "IEF", "GLD", "SHY"]].sum(axis=1), 1, atol=1e-12, rtol=0
    )
    assert (allocations[["A", "B", "C"]] >= 0).all().all()
    assert (exposures[["SPY", "IEF", "GLD", "SHY"]] >= 0).all().all()
    for model in ("linear", "mlp", "transformer", "linear_flat"):
        members = allocations[allocations.policy.isin([f"{model}_seed_{s}" for s in range(10)])]
        mean = members.groupby("execution")[["A", "B", "C"]].mean()
        ensemble = allocations[allocations.policy == f"{model}_ensemble"].set_index("execution")
        np.testing.assert_allclose(
            mean, ensemble.loc[mean.index, ["A", "B", "C"]], atol=1e-12, rtol=0
        )
        for name, group in allocations[allocations.policy.str.startswith(model + "_")].groupby(
            "policy"
        ):
            values = group[["A", "B", "C"]].to_numpy()
            share = ((values == 1).any(1) & ((values == 0).sum(1) == 2)).mean()
            assert abs(share - ladder.loc[name, "vertex_share"]) <= 1e-12
    folds = pd.read_csv(final / "fold_metrics.csv")
    assert len(folds) == 14 * 52 and set(folds.year) == set(range(2013, 2027))
    excluded = ladder[ladder.status == "excluded"]
    assert set(excluded.index) == {"mlp_flat", "lstm"} and excluded.sharpe.isna().all()
    assert not subprocess.check_output(
        [
            "git",
            "diff",
            "protocol-freeze",
            "--",
            "docs/PROTOCOL.md",
            "configs/protocol.yaml",
            "configs/protocol.lock",
        ],
        cwd=ROOT,
    )
    frozen = {
        "c6f429dff1033afd2021104039ab1c8bfbb846cc": [
            "tests/unit/test_schedule.py",
            "tests/unit/test_simulator.py",
            "tests/property/test_accounting.py",
            "tests/slow/test_real_schedule.py",
            "tests/reference",
        ],
        "4e2ae9df2b170323ef4ee85cddcf6b8d808ec287": [
            "tests/unit/test_features.py",
            "tests/leakage/test_feature_poisoning.py",
        ],
    }
    for commit, paths in frozen.items():
        assert not subprocess.check_output(
            ["git", "diff", "--diff-filter=MD", "--name-only", commit, "--", *paths], cwd=ROOT
        )
    coverage_file = ROOT / "results/cache/t13_coverage.json"
    core_coverage = {}
    if coverage_file.exists():
        coverage = json.loads(coverage_file.read_text("utf-8"))
        for filename, item in coverage["files"].items():
            filename = filename.replace("\\", "/")
            if any(
                part in filename for part in ("/data/", "/features/", "/strategies/", "/portfolio/")
            ) or filename.endswith(("/schedule.py", "/walkforward.py")):
                core_coverage[filename] = item["summary"]["percent_covered"]
                assert core_coverage[filename] >= 90, filename
    controls = ROOT / "results/controls/t13.json"
    if controls.exists():
        reference = json.loads((ROOT / "results/controls/t08.json").read_text("utf-8"))
        actual = json.loads(controls.read_text("utf-8"))
        assert not actual["hard_stops"] and actual["metrics"] == reference["metrics"]
    return {
        "primary_gate": True,
        "robustness_gate": True,
        "cost_monotonicity_all_policies": True,
        "friday_matches_original": True,
        "seed_ensembles_and_vertices": True,
        "simplex_allocations_and_exposures": True,
        "all_folds_and_exclusions_reported": True,
        "protocol_and_frozen_judges_unchanged": True,
        "new_production_training_runs": 0,
        "core_coverage_percent": core_coverage,
        "final_controls_identical_to_t08": controls.exists(),
        "limitations": [
            "Unknown exact ends of human T10 stops; wall time is a lower bound",
            "Fresh full-training reproduction was prepared but not executed",
            "Optional bootstrap coverage simulation/universe/neural-weekday/permutation omitted",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passed", type=int, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--fast-passed", type=int, required=True)
    parser.add_argument("--fast-seconds", type=float, required=True)
    args = parser.parse_args()
    result = review()
    result["full_suite"] = {
        "passed": args.passed,
        "seconds": args.seconds,
        "command": "uv run pytest -q",
    }
    result["fast_suite"] = {
        "passed": args.fast_passed,
        "seconds": args.fast_seconds,
        "command": 'uv run pytest -m "not slow" -q',
    }
    (ROOT / "results/final/verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(result))
