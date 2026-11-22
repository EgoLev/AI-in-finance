"""Execution-year assignment, continuous costs and exact admitted job coverage."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.study2.inputs import draft
from aatc.study2.walk import fold_masks, replay_stitched, walk_units

pytestmark = pytest.mark.unit


def test_execution_year_and_training_exit_purge_hand_case():
    schedule = pd.DataFrame(
        {
            "decision": pd.to_datetime(["2012-12-07", "2012-12-14", "2012-12-28"]),
            "execution": pd.to_datetime(["2012-12-10", "2012-12-17", "2013-01-02"]),
            "exit": pd.to_datetime(["2012-12-17", "2012-12-24", "2013-01-07"]),
        }
    )
    train, test = fold_masks(schedule, 2013)
    np.testing.assert_array_equal(train, [True, True, False])
    np.testing.assert_array_equal(test, [False, False, True])


def test_stitch_preserves_turnover_across_year_boundary_and_rejects_gap():
    q = np.eye(4)[:3][None]
    one = dict(
        execution=np.array([1]),
        exit=np.array([2]),
        allocations=np.array([[1.0, 0, 0]]),
        sleeves=q,
        returns=np.zeros((1, 4)),
    )
    two = dict(
        execution=np.array([2]),
        exit=np.array([3]),
        allocations=np.array([[0.0, 1, 0]]),
        sleeves=q,
        returns=np.zeros((1, 4)),
    )
    result = replay_stitched([one, two], load_protocol())
    np.testing.assert_allclose(result["net"], [0, -0.001], atol=1e-12, rtol=0)
    with pytest.raises(ValueError, match="contiguous"):
        replay_stitched([one, {**two, "execution": np.array([4])}], load_protocol())


def test_walk_coverage_and_withdrawn_variants_cannot_be_planned():
    spec = draft(Path.cwd())
    spec["calibration"]["selected_A1a"] = {
        m: dict(lr=0.001, decay=0.01, epochs=100) for m in spec["runtime"]["models"]
    }
    assert len(walk_units(spec, "A1a", list(range(2013, 2027)))) == 14 * 21
    assert len(walk_units(spec, "K", list(range(2013, 2027)))) == 14 * 11
    for variant in ("A1b", "A1c"):
        with pytest.raises(ValueError, match="withdrawn"):
            walk_units(spec, variant, [2013])
