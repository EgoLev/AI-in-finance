"""Hand calculations for the concentration diagnostic's pure helpers."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).resolve().parents[2] / "scripts/study5_concentration_diagnosis.py"
spec = importlib.util.spec_from_file_location("concentration_diagnosis", path)
assert spec is not None and spec.loader is not None
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


def test_top_shares_and_effective_industries() -> None:
    weights = np.array([[0.4, 0.3, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]])
    np.testing.assert_allclose(diagnostic.top_share(weights, 3), [0.9, 0.75])
    np.testing.assert_allclose(diagnostic.effective_industries(weights), [1 / 0.3, 4])
    assert diagnostic.consecutive_spearman(weights) != diagnostic.consecutive_spearman(weights)


def test_drawdown_includes_initial_wealth() -> None:
    assert diagnostic.drawdown(np.array([-0.2, 0.25, -0.1])) == pytest.approx(0.2)


def test_independent_accounting() -> None:
    weights = np.array([[0.5, 0.5], [0.5, 0.5]])
    returns = np.array([[0.2, 0.0], [0.1, 0.0]])
    net, turnover = diagnostic.independent_accounting(weights, returns, 0.01)
    np.testing.assert_allclose(turnover, [0, 1 / 11], atol=1e-15)
    np.testing.assert_allclose(net, [0.1, (1 - 0.01 / 11) * 1.05 - 1], atol=1e-15)
    assert diagnostic.turnover_stats(turnover)["median"] == pytest.approx(1 / 22)


def test_paired_bootstrap_zero_standard_error() -> None:
    indices = np.tile(np.arange(4), (10, 1))
    a, b = np.full(4, 0.02), np.full(4, 0.01)
    result = diagnostic.paired_ceq(a, b, indices, 0.5, 52)
    assert result["difference"] == pytest.approx(0.52)
    assert result["se"] == 0
    assert np.isposinf(result["ratio"])
    assert np.isnan(diagnostic.paired_ceq(a, a, indices, 0.5, 52)["ratio"])
