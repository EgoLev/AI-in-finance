"""Independent first-fold comparison cannot be bypassed by a stale success marker."""

from pathlib import Path

import numpy as np
import pytest

from aatc.study2 import production
from aatc.study2.artifacts import publish_json, write_arrays
from aatc.study2.inputs import draft
from aatc.study2.seal import digest
from aatc.study2.walk import walk_units

pytestmark = pytest.mark.integration


def test_complete_first_fold_revalidated_before_later_folds(tmp_path, monkeypatch):
    spec = draft(Path.cwd())
    spec["calibration"]["selected_A1a"] = {
        m: dict(lr=0.001, decay=0.01, epochs=100) for m in spec["runtime"]["models"]
    }
    monkeypatch.setattr(production, "draft", lambda root: spec)
    units = walk_units(spec, "A1a", [2013])
    actual = []
    for step in ("scratch-A1a", "A1a"):
        for i, unit in enumerate(units):
            target = tmp_path / "results/study2/runs" / step / "units" / unit["id"]
            write_arrays(
                tmp_path,
                target / "arrays.npz",
                {"allocations": np.array([float(i)])},
                dict(step=step),
            )
            record = dict(unit=unit, arrays_sha256=digest(target / "arrays.npz"))
            publish_json(target / "complete.json", record)
            if step == "A1a":
                actual.append(record)
    marker = tmp_path / "results/study2/runs/A1a/FIRST_FOLD.json"
    with pytest.raises(ValueError, match="incomplete"):
        production.first_fold_barrier(tmp_path, "A1a", actual[:-1])
    assert not marker.exists()
    production.first_fold_barrier(tmp_path, "A1a", actual)
    assert marker.exists()
    path = tmp_path / "results/study2/runs/A1a/units" / units[0]["id"] / "arrays.npz"
    path.write_bytes(b"changed synthetic fixture")
    with pytest.raises(ValueError, match="hash changed"):
        production.first_fold_barrier(tmp_path, "A1a", actual)


def test_suspicious_guards_include_individual_seeds_and_strict_boundaries():
    scores = {
        "diagnostic_static-0": np.array([0.0, 0.0]),
        "anchor": np.array([0.0, 0.0]),
        "linear-0": np.array([0.5, 0.0]),
        "transformer": np.array([0.4, 0.0]),
    }
    null = np.tile([1.0, 1.0], (1000, 1))
    suspicious, _ = production.suspicious_metrics(scores, null)
    assert not suspicious
    scores["linear-0"][0] += 1e-12
    suspicious, _ = production.suspicious_metrics(scores, null)
    assert "linear-0" in suspicious
    scores["linear-0"][0] = 0.5
    null[:990, 0] = 0
    suspicious, ranks = production.suspicious_metrics(scores, null)
    assert ranks["linear-0::Sharpe"] == 99 and not suspicious
    null[990, 0] = 0
    suspicious, _ = production.suspicious_metrics(scores, null)
    assert "linear-0::Sharpe-placebo-percentile" in suspicious
    scores["transformer"][1] = 2
    suspicious, _ = production.suspicious_metrics(scores, null)
    assert "transformer::CEQ-placebo-percentile" in suspicious
