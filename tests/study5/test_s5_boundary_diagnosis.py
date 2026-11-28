"""Synthetic checks for the boundary diagnosis calculations."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "boundary_diagnosis", Path(__file__).resolve().parents[2] / "scripts/study5_boundary_diagnosis.py"
)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_movement() -> None:
    weights = np.array([[[0.75, 0.25, 0.0], [0.0, 1.0, 0.0]]])
    masks = np.array([[[1, 1, 0], [0, 1, 0]]])
    np.testing.assert_allclose(module.movement(weights, masks), [0.25])


@pytest.mark.parametrize("factor,verdict", [(0.999, "plateau"), (1.001, "extend")])
def test_threshold(factor: float, verdict: str) -> None:
    indices = np.array([[0, 0], [1, 1], [0, 1], [1, 0]])
    base = np.array([[0.0, 1.0], [0.0, 0.0]])[None, :, :]
    initial = module.diagnosis(base, indices, 0.0, 1.0)
    base[:, 1, :] += initial["improvement"] - factor * initial["se"]
    result = module.diagnosis(base, indices, 0.0, 1.0)
    assert result["ratio"] == pytest.approx(factor)
    assert result["verdict"] == verdict
