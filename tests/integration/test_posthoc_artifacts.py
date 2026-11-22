"""Post-hoc exploratory (not pre-registered): artifacts preserve the frozen study."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc.evaluation.metrics import paired_estimands
from aatc.evaluation.posthoc import case_moves, hac_attribution

pytestmark = pytest.mark.integration
FINAL = Path("results/final")
POST = FINAL / "posthoc"


def test_original_numerical_source_and_primary_are_unchanged():
    context = json.loads((FINAL / "study_context.json").read_text("utf-8"))
    analysis = json.loads((POST / "analysis.json").read_text("utf-8"))
    assert (
        hashlib.sha256((FINAL / "artifacts.json").read_bytes()).hexdigest()
        == analysis["original_inventory_sha256"]
    )
    for name, digest in context["source_sha256"].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    original = pd.read_csv(FINAL / "ladder.csv").set_index("policy")
    new = pd.read_csv(POST / "benchmarks.csv").set_index("policy")
    # CSV inference treats an entirely empty string column as float; values must still match.
    pd.testing.assert_frame_equal(new[original.columns], original.loc[new.index], check_dtype=False)
    weekly = pd.read_csv(FINAL / "weekly_returns.csv")
    np.testing.assert_array_equal(weekly.spy, weekly.sleeve_C)


def test_saved_path_points_and_attribution():
    weekly = pd.read_csv(FINAL / "weekly_returns.csv")
    config = json.loads((FINAL / "study_context.json").read_text("utf-8"))["protocol"]
    ann = config["evaluation"]["annualization"]
    lam = config["training"]["lambda"]
    rf = weekly.risk_free.to_numpy()
    for row in pd.read_csv(POST / "benchmark_cis.csv").itertuples():
        score = paired_estimands(weekly[row.model].to_numpy(), rf, ann, lam)
        base = paired_estimands(weekly[row.benchmark].to_numpy(), rf, ann, lam)
        assert row.estimate == pytest.approx((score - base)[int(row.metric == "ceq")], abs=1e-9)
        assert row.lower <= row.upper
    for row in pd.read_csv(POST / "attribution.csv").to_dict("records"):
        expected = hac_attribution(
            (weekly[row["policy"]] - weekly.static_optimal).to_numpy(),
            (weekly.spy - weekly.risk_free).to_numpy(),
            8,
            ann,
        )
        for key, value in expected.items():
            assert row[key] == pytest.approx(value, abs=1e-12)


def test_case_artifacts_and_decomposition():
    for row in pd.read_csv(POST / "case2022.csv").to_dict("records"):
        a = pd.read_csv(FINAL / f"case2022_allocations_{row['policy']}.csv")
        expected = case_moves(a[["A", "B", "C"]].to_numpy())
        for key, value in expected.items():
            assert row[key] == pytest.approx(value, abs=1e-12)
    result = json.loads((POST / "analysis.json").read_text("utf-8"))
    primary = json.loads((FINAL / "primary.json").read_text("utf-8"))
    d = result["timing_tilt"]
    for metric in ("sharpe", "ceq"):
        assert d[f"timing_delta_{metric}"] + d[f"tilt_delta_{metric}"] == pytest.approx(
            primary[f"delta_{metric}"], abs=1e-9
        )
    assert result["bootstrap"]["draws"] == primary["bootstrap"]["draws"]
    assert result["bootstrap"]["seed"] == primary["bootstrap"]["seed"]
    anchors = pd.read_csv(POST / "static_anchor.csv")
    np.testing.assert_allclose(anchors[["A", "B", "C"]].sum(axis=1), 1, atol=1e-12)
    assert anchors.year.tolist() == list(range(2013, 2027))
