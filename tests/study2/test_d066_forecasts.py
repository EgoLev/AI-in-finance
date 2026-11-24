"""Hand DM/Holm/loss cases and metadata-only optional cost eligibility."""

import math
from pathlib import Path

import numpy as np
import pytest

from aatc.study2.forecast_evaluation import cost_bound, dm_test, holm, summarize
from aatc.study2.inputs import draft

pytestmark = pytest.mark.unit


def test_dm_population_hac_and_holm_hand_cases():
    value = dm_test(np.array([2.0, 4.0]), 0)
    assert value["mean_loss_difference"] == 3
    assert value["HAC_SE"] == np.sqrt(0.5)
    assert value["p"] == pytest.approx(math.erfc(3), abs=1e-12)
    assert dm_test(np.zeros(10), 4)["p"] == 1
    assert holm([0.01, 0.03, 0.02]) == pytest.approx([0.03, 0.04, 0.04], abs=1e-12)


def test_full_family_identical_forecasts_has_zero_losses_and_p_one():
    spec = draft(Path.cwd())
    arrays = {
        a + "::" + field: np.ones(10)
        for a in spec["forecast_evaluation"]["assets"]
        for field in ("realized", "LSTM", "EWMA", "HAR-RV")
    }
    result = summarize([arrays], spec)
    assert len(result["scores"]) == 9 and len(result["tests"]) == 12
    assert all(s["QLIKE"] == s["MSE-log-variance"] == 0 for s in result["scores"])
    assert all(t["p"] == t["Holm_p"] == 1 for t in result["tests"])
    assert result["policy_input"] is False


def test_optional_cost_uses_saved_measurement_and_fixed_bound_only():
    bound = cost_bound(Path.cwd())
    assert bound["measured_dev_unit_seconds"] == 32.25
    assert bound["span_ratio"] == 100 / 84
    assert bound["projected_hours"] == pytest.approx((14 * 32.25 * 100 / 84 * 1.25 + 600) / 3600)
    assert bound["eligible"] is True
