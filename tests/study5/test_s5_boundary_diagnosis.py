"""Synthetic checks for the boundary diagnosis calculations."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "boundary_diagnosis",
    Path(__file__).resolve().parents[2] / "scripts/study5_boundary_diagnosis.py",
)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_movement() -> None:
    weights = np.array([[[0.75, 0.25, 0.0], [0.0, 1.0, 0.0]]])
    masks = np.array([[[1, 1, 0], [0, 1, 0]]])
    np.testing.assert_allclose(module.movement(weights, masks), [0.25])


@pytest.mark.parametrize(
    "ratio,expected",
    [(0.999999, "plateau"), (1.0, "extend"), (1.000001, "extend"), (-3.0, "plateau")],
)
def test_threshold(ratio: float, expected: str) -> None:
    assert module.verdict(ratio) == expected


def test_diagnosis_sign_and_se() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 0.01, size=(3, 1, 200))
    better = base + 0.001 + rng.normal(0.0, 0.002, size=base.shape)
    returns = np.concatenate([base, better], axis=1)  # checkpoint 400, then 800
    indices = module.bootstrap_indices(200, 500, 8, 1)
    result = module.diagnosis(returns, indices, 0.0, 52.0)
    assert result["improvement"] > 0  # 800 has the smaller loss
    assert result["se"] > 0
    assert result["ratio"] == pytest.approx(result["improvement"] / result["se"])
    assert result["verdict"] == module.verdict(result["ratio"])
