"""Study 5 simulator-parameter estimation: cutoff guard, poisoning, units, estimator sanity.

Offline, synthetic data only, files under tmp_path. Lives in tests/study2 because the Study 1
preservation test requires the rest of tests/ to equal v1.1.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/study45_data/estimate_sim_params.py"
DRAWS = 5


def load_module():
    spec = importlib.util.spec_from_file_location("estimate_sim_params", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


est = load_module()


def simulate_heston(n, kappa, theta, xi, rho, seed, v0=None):
    """Euler path of the same discretization the estimator inverts (floor keeps v > 0)."""
    rng = np.random.default_rng(seed)
    dt = est.DT
    v = np.empty(n + 1)
    v[0] = theta if v0 is None else v0
    x = np.empty(n)
    for t in range(n):
        z1, z2 = rng.standard_normal(2)
        zv = rho * z1 + math.sqrt(1.0 - rho**2) * z2
        x[t] = math.sqrt(v[t] * dt) * z1
        v[t + 1] = max(v[t] + kappa * (theta - v[t]) * dt + xi * math.sqrt(v[t] * dt) * zv, 0.002)
    return v, x


def write_synthetic(directory, seed=7, end="2014-06-30"):
    """SPY (Close, Dividends, Adj Close) and VIX (percent) parquet files on one calendar."""
    dates = pd.bdate_range("2005-01-03", end, name="Date")
    v, x = simulate_heston(len(dates) - 1, 4.0, 0.04, 0.4, -0.7, seed)
    close = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(x)]))
    dividends = np.zeros(len(dates))
    dividends[50::63] = 0.4
    spy = pd.DataFrame(
        {"Open": close, "Close": close, "Adj Close": close, "Dividends": dividends}, index=dates
    )
    vix = pd.DataFrame({"Close": 100.0 * np.sqrt(v)}, index=dates)
    directory.mkdir(parents=True, exist_ok=True)
    spy.to_parquet(directory / "SPY.parquet")
    vix.to_parquet(directory / "VIX.parquet")
    return spy, vix


def test_vix_units_percent_to_variance_and_decimal_rejected():
    out = est.vix_percent_to_variance(np.array([20.0, 12.5, 80.0]))
    np.testing.assert_allclose(out, [0.04, 0.015625, 0.64], rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="percent"):
        est.vix_percent_to_variance(np.array([0.2, 0.15]))  # decimal units
    with pytest.raises(ValueError, match="percent"):
        est.vix_percent_to_variance(np.array([20.0, np.nan]))


def test_spy_log_total_return_hand_computed_and_unit_guard():
    dates = pd.to_datetime(["2012-01-03", "2012-01-04", "2012-01-05"])
    frame = pd.DataFrame({"Close": [100.0, 101.0, 99.0], "Dividends": [0.0, 0.0, 1.0]}, dates)
    x = est.spy_log_returns(frame)
    assert list(x.index) == list(dates[1:])
    assert abs(x.iloc[0] - math.log(1.01)) < 1e-12
    assert abs(x.iloc[1] - math.log(100.0 / 101.0)) < 1e-12  # dividend credited on ex-date
    with pytest.raises(ValueError, match="decimals"):
        est.spy_log_returns(pd.DataFrame({"Close": [1.0, 3.0], "Dividends": [0.0, 0.0]}))


def test_cutoff_guard_rejects_later_rows():
    good = pd.DatetimeIndex(["2012-12-28", "2012-12-31"])
    est.assert_within_cutoff(good, "x")
    with pytest.raises(ValueError, match="after cutoff"):
        est.assert_within_cutoff(pd.DatetimeIndex(["2012-12-31", "2013-01-02"]), "x")


def test_guarded_loader_never_returns_rows_after_cutoff(tmp_path):
    write_synthetic(tmp_path)
    frame = est.load_guarded(tmp_path / "VIX.parquet", ("Close",), "VIX")
    assert frame.index.max() == pd.Timestamp("2012-12-31")
    assert est.file_metadata(tmp_path / "VIX.parquet")["last_date"] == "2014-06-30"


def test_poisoning_after_cutoff_leaves_every_estimate_bit_identical(tmp_path):
    spy, vix = write_synthetic(tmp_path / "base")
    base = est.estimate(tmp_path / "base/SPY.parquet", tmp_path / "base/VIX.parquet", DRAWS)

    later = spy.index > pd.Timestamp("2012-12-31")
    poisoned = tmp_path / "poisoned"
    poisoned.mkdir()
    bad_spy = spy.copy()
    bad_spy.loc[later, ["Close", "Adj Close"]] = -1e6  # would break log returns if read
    bad_spy.loc[later, "Dividends"] = np.nan
    bad_vix = vix.copy()
    bad_vix.loc[later, "Close"] = np.nan  # would fail the unit check if read
    bad_vix = bad_vix.drop(bad_vix.index[later][::3])  # calendar mismatch after the cutoff
    bad_spy.to_parquet(poisoned / "SPY.parquet")
    bad_vix.to_parquet(poisoned / "VIX.parquet")
    hit = est.estimate(poisoned / "SPY.parquet", poisoned / "VIX.parquet", DRAWS)

    removed = tmp_path / "removed"
    removed.mkdir()
    spy.loc[~later].to_parquet(removed / "SPY.parquet")
    vix.loc[~later].to_parquet(removed / "VIX.parquet")
    cut = est.estimate(removed / "SPY.parquet", removed / "VIX.parquet", DRAWS)

    reference = json.dumps(base, sort_keys=True)
    assert json.dumps(hit, sort_keys=True) == reference
    assert json.dumps(cut, sort_keys=True) == reference
    assert base["cutoff_assertion"]["all_used_dates_le_cutoff"] is True

    # Control: a change on or before the cutoff does move the estimates.
    moved = tmp_path / "moved"
    moved.mkdir()
    spy.to_parquet(moved / "SPY.parquet")
    shifted = vix.copy()
    shifted.loc[pd.Timestamp("2012-12-31"), "Close"] *= 1.5
    shifted.to_parquet(moved / "VIX.parquet")
    changed = est.estimate(moved / "SPY.parquet", moved / "VIX.parquet", DRAWS)
    baseline_kappa = base["windows"]["full"]["heston"]["kappa"]
    assert changed["windows"]["full"]["heston"]["kappa"] != baseline_kappa


def test_calendar_mismatch_on_or_before_cutoff_raises(tmp_path):
    _, vix = write_synthetic(tmp_path, end="2012-12-31")
    vix.drop(pd.Timestamp("2011-06-15")).to_parquet(tmp_path / "VIX.parquet")
    with pytest.raises(ValueError, match="calendars differ"):
        est.estimate(tmp_path / "SPY.parquet", tmp_path / "VIX.parquet", DRAWS)


def test_heston_fit_recovers_known_parameters():
    # Feller ratio 2*4*0.04/0.25^2 = 5.1, so the positivity floor is practically never hit
    # (a binding floor adds upward drift at low v and biases kappa upward).
    v, x = simulate_heston(150_000, 4.0, 0.04, 0.25, -0.7, seed=3)
    assert np.mean(v <= 0.002) < 1e-4
    fit = est.heston_fit(v[:-1], v[1:], x)
    assert abs(fit["kappa"] - 4.0) < 4 * fit["kappa_se"]
    assert abs(fit["theta"] - 0.04) < 0.004
    assert abs(fit["xi"] - 0.25) < 0.01
    assert abs(fit["rho"] + 0.7) < 0.02


def test_ranges_follow_predeclared_rules():
    assert est.multiplicative_range(2.0) == [2.0 / 1.25, 2.0 * 1.25]
    assert est.rho_range(-0.7) == pytest.approx([-0.8, -0.6], abs=1e-15)
    assert est.rho_range(-0.05) == [-0.15000000000000002, -0.1]
    assert est.rho_range(-0.95) == pytest.approx([-0.99, -0.85], abs=1e-15)


def test_stationary_bootstrap_is_seeded_and_in_range():
    a = est.stationary_indices(500, np.random.default_rng(est.BOOT_SEED))
    b = est.stationary_indices(500, np.random.default_rng(est.BOOT_SEED))
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() < 500
    continuing = np.mean(a[1:] == (a[:-1] + 1) % 500)
    assert continuing > 0.9  # mean block length 20 -> about 95 % continuations


def test_bootstrap_sigma_vix_uses_all_levels(monkeypatch):
    v, x = simulate_heston(500, 4.0, 0.04, 0.4, -0.7, seed=7)
    levels = 100.0 * np.sqrt(v)
    monkeypatch.setattr(est, "stationary_indices", lambda n, rng: np.arange(n))
    result = est.bootstrap(x, levels, v[:-1], v[1:], x, draws=2)
    assert result["sigma_vix"]["p2_5"] == pytest.approx(np.mean(levels) / 100.0, abs=1e-12)
    assert result["kappa_theta_interval_condition"] == "kappa > 0"


def test_residual_autocorrelation_excludes_segment_boundary():
    residuals = np.array([1.0, -2.0, 3.0, 10.0, 8.0, -7.0])
    stats = est.moments(residuals, [3, 3])
    previous = np.array([1.0, -2.0, 10.0, 8.0])
    following = np.array([-2.0, 3.0, 8.0, -7.0])
    assert stats["lag1_autocorr"] == pytest.approx(np.corrcoef(previous, following)[0, 1])
    assert stats["lag1_autocorr_squared"] == pytest.approx(
        np.corrcoef(previous**2, following**2)[0, 1]
    )


def test_main_refuses_overwrite_and_writes_cutoff_field(tmp_path, monkeypatch):
    write_synthetic(tmp_path)
    original = est.estimate
    monkeypatch.setattr(est, "estimate", lambda s, v: original(s, v, DRAWS))
    out = tmp_path / "out/estimation.json"
    args = ["--spy", str(tmp_path / "SPY.parquet"), "--vix", str(tmp_path / "VIX.parquet")]
    assert est.main([*args, "--out", str(out)]) == 0
    data = json.loads(out.read_text("utf-8"))
    assert data["cutoff"] == "2012-12-31"
    assert data["inputs"]["vix"]["file_metadata"]["last_date"] == "2014-06-30"
    assert len(data["inputs"]["spy"]["sha256"]) == 64
    out.write_text("keep", encoding="utf-8")
    assert est.main([*args, "--out", str(out)]) == 2
    assert out.read_text("utf-8") == "keep"
    assert est.main([*args, "--out", str(out), "--force"]) == 0
