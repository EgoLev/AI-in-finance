"""Execution-year assignment, continuous costs and exact admitted job coverage."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from aatc.config import load_protocol
from aatc.features.normalizer import Normalizer
from aatc.study2.inputs import Prepared, draft
from aatc.study2.production import compare_arrays
from aatc.study2.walk import confirmation_batch, fit_fold, fold_masks, replay_stitched, walk_units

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


def test_confirmation_changes_only_c_and_one_return_column():
    dates = pd.bdate_range("2000-01-03", periods=2)
    schedule = pd.DataFrame(dict(execution=dates[:1], exit=dates[1:]))
    norm = Normalizer.fit(pd.DataFrame({"x": [1.0, 2.0]}, index=dates), dates[-1], 5)
    x = torch.zeros(1, 60, 35, dtype=torch.float64)
    q = torch.tensor(np.eye(4)[:3][None])
    r = torch.zeros(1, 4, dtype=torch.float64)
    source = Prepared((x, q, r), schedule, norm, ("SPY", "IEF", "GLD", "SHY"))
    equity = pd.DataFrame(dict(Open=[10.0, 11.0], Dividends=[0.0, 0.0]), index=dates)
    changed = confirmation_batch(source, equity)
    assert changed.batch[0] is x and changed.normalizer is norm
    assert changed.batch[1].shape == (1, 3, 5)
    assert torch.equal(changed.batch[1][:, :2, :4], q[:, :2])
    np.testing.assert_array_equal(changed.batch[1][0, 2].numpy(), [0, 0, 0, 0, 1])
    assert changed.batch[2][0, -1].item() == pytest.approx(0.1, abs=1e-12)


def test_byte_comparison_checks_state_dtype_and_shape_not_container_metadata():
    value = {"state": np.array([1.0], dtype=np.float64), "__metadata__": np.array("left")}
    compare_arrays(value, {**value, "__metadata__": np.array("right")})
    for changed in (np.array([1.0], dtype=np.float32), np.array([[1.0]]), np.array([1.0 + 1e-14])):
        with pytest.raises(ValueError, match="byte comparison"):
            compare_arrays(value, {"state": changed})


@pytest.mark.slow
@pytest.mark.leakage
@pytest.mark.parametrize("variant", ["A1a", "K"])
def test_actual_fold_training_state_is_invariant_to_all_future_quotes(
    monkeypatch, synthetic_market, variant
):
    from aatc.study2 import walk

    frames = {k: v.copy() for k, v in synthetic_market(514)._frames.items()}
    frames["EWJ"] = frames["SPY"].copy()
    spec = draft(Path.cwd())
    monkeypatch.setattr(walk, "draft", lambda root: spec)
    monkeypatch.setattr(walk, "load_primary", lambda root, until: frames)
    monkeypatch.setattr(walk, "confirmation_frames", lambda root, until: frames)
    end = pd.Timestamp("2010-12-31")
    for name in spec["runtime"]["models"]:
        unit = dict(year=2011, variant=variant, model=name, seed=0, epochs=2, lr=0.001, decay=0.01)
        before, metadata = fit_fold(Path.cwd(), unit)
        assert pd.Timestamp(metadata["train_last_exit"]) <= end
        clean = {k: f.copy() for k, f in frames.items()}
        for f in frames.values():
            numeric = f.select_dtypes(include="number").columns
            f.loc[f.index > end, numeric] *= 1.7
        after, _ = fit_fold(Path.cwd(), unit)
        for key in before:
            if key.startswith("state::") or key.startswith("normalizer_"):
                assert before[key].tobytes() == after[key].tobytes()
        frames.clear()
        frames.update(clean)
