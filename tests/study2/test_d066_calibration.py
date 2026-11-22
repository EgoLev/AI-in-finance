"""Hand loss selection and exact registered coverage, without real-data fitting."""

from pathlib import Path

import pytest

from aatc.study2.calibration import calibration_units, select_grid
from aatc.study2.inputs import draft

pytestmark = pytest.mark.unit


def test_complete_grid_equal_loss_uses_registered_tie_rule():
    spec = draft(Path.cwd())
    units = calibration_units(spec)
    assert len(units) == 4 * 3 * 2 * 3
    rows = [
        dict(
            unit=u,
            metrics=dict(
                checkpoints=[
                    dict(epochs=e, val_loss=2.0) for e in spec["calibration"]["epochs_grid"]
                ]
            ),
        )
        for u in units
    ]
    result = select_grid(rows, spec)
    assert len(result["candidates"]) == 4 * 3 * 2 * 3
    for point in result["selected"].values():
        assert (point["epochs"], point["decay"], point["lr"]) == (100, 0.01, 0.0001)
        assert point["mean_val_loss"] == 2
    with pytest.raises(ValueError, match="every registered"):
        select_grid(rows[:-1], spec)
