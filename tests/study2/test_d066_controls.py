"""D-066 software repairs: production scaling and complete aggregate verdicts."""

from pathlib import Path

import numpy as np
import pytest
import torch

from aatc.study2.workflow import finalize, normalized_control, plan

pytestmark = pytest.mark.unit


def test_control_scaling_hand_case_and_future_poison():
    x = torch.tensor([[[1.0], [3.0]], [[100.0], [-100.0]]], dtype=torch.float64)
    batch = x, torch.zeros(2, 3, 4), torch.zeros(2, 4)
    result, norm = normalized_control(batch, 1, 5)
    assert norm.mean.iloc[0] == 2
    assert norm.std.iloc[0] == np.sqrt(2)
    np.testing.assert_allclose(result[0][0].numpy().ravel(), [-1 / np.sqrt(2), 1 / np.sqrt(2)])
    np.testing.assert_array_equal(result[0][1].numpy().ravel(), [5, -5])
    x[1] *= 999
    poisoned, changed = normalized_control(batch, 1, 5)
    assert changed.mean.equals(norm.mean) and changed.std.equals(norm.std)
    assert poisoned[0][0].numpy().tobytes() == result[0][0].numpy().tobytes()


def test_aggregate_cannot_ignore_failed_overfit_or_last_day_unit():
    rows = [
        dict(unit=dict(control="sequence", model=m), metrics=dict(delta_sharpe=v))
        for m, v in (("mlp", 0), ("transformer", 1))
    ]
    rows += [dict(unit=dict(control="noise"), metrics=dict(delta_sharpe=0)) for _ in range(20)]
    assert finalize(Path.cwd(), "controls-A1a-D066", rows)["passed"]
    for control in ("overfit", "last"):
        failed = dict(unit=dict(control=control), metrics=dict(passed=False))
        assert not finalize(Path.cwd(), "controls-A1a-D066", [*rows, failed])["passed"]


def test_corrected_controls_have_new_immutable_namespace_and_all_units():
    units = plan(Path.cwd(), "controls-A1a-D066")
    assert len(units) == 28
    assert all(u["normalize"] and u["variant"] == "A1a" for u in units)
    assert all(u["epochs"] == 1000 for u in units)
