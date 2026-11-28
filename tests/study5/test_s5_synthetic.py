"""Synthetic control generator: draws, equations, calendar and causality (PROTOCOL section 10)."""

import numpy as np
import pandas as pd
import pytest

from aatc.study5.config import StudyConfig, load_config
from aatc.study5.synthetic import (
    KINDS,
    Shocks,
    build_synthetic_panel,
    draw_shocks,
    generate,
    make_dataset,
    n_weeks_and_days,
    planted_drift,
)

pytestmark = pytest.mark.unit

WARMUP = 60
WEEKS = 160


def tiny_config(assets: int = 6, weeks: int = WEEKS, warmup: int = WARMUP) -> StudyConfig:
    """A smaller `controls` block for tests only; the frozen files are not touched."""
    cfg = load_config()
    gen = cfg.controls.generator.model_copy(update={"warmup_weeks": warmup})
    ctl = cfg.controls.model_copy(
        update={
            "assets": assets,
            "weeks": weeks,
            "train_weeks": weeks - 30,
            "test_weeks": 30,
            "generator": gen,
        }
    )
    return cfg.model_copy(update={"controls": ctl})


def test_draw_order_and_determinism() -> None:
    cfg = tiny_config()
    n_weeks, n_days = n_weeks_and_days(cfg)
    assert (n_weeks, n_days) == (WARMUP + WEEKS + 2, 5 * (WARMUP + WEEKS) + 11)
    rng = np.random.default_rng(cfg.controls.seed_start + 3)
    eps = rng.standard_normal((n_days, 6))
    eta = rng.standard_normal((n_weeks, 6))
    a0 = rng.standard_normal(6)
    nu = rng.standard_normal(n_weeks)
    u0 = rng.standard_normal()
    shocks = draw_shocks(3, cfg)
    for got, want in ((shocks.eps, eps), (shocks.eta, eta), (shocks.a0, a0), (shocks.nu, nu)):
        assert np.array_equal(got, want)
    assert shocks.u0 == u0
    for kind in KINDS:
        first, again = make_dataset(kind, 3, cfg), make_dataset(kind, 3, cfg)
        assert first.industries.equals(again.industries)
        assert np.array_equal(first.u, again.u)
        assert not first.industries.equals(make_dataset(kind, 4, cfg).industries)
    with pytest.raises(ValueError):
        make_dataset("signal", 0, cfg)
    with pytest.raises(ValueError):
        make_dataset("noise", -1, cfg)


def test_datasets_share_the_same_shocks() -> None:
    cfg = tiny_config()
    noise, alloc, var = (
        make_dataset(kind, 1, cfg) for kind in ("noise", "planted_alloc", "planted_var")
    )
    assert np.array_equal(noise.eps, alloc.eps) and np.array_equal(noise.eps, var.eps)
    assert np.array_equal(noise.u, var.u)
    for data in (noise, var):
        assert np.array_equal(np.sign(data.industries.to_numpy()), np.sign(noise.eps))
    # The drift starts at the first decision with a 21-day window (week 4), acting on days 26+.
    first_drift = 5 * 4 + 6
    assert np.array_equal(
        noise.industries.to_numpy()[:first_drift], alloc.industries.to_numpy()[:first_drift]
    )
    assert not np.array_equal(noise.industries.to_numpy(), alloc.industries.to_numpy())
    assert np.all(alloc.drift[:4] == 0) and np.any(alloc.drift[4] != 0)
    assert np.all(noise.drift == 0) and np.all(var.drift == 0)


def test_noise_has_constant_volatility_and_no_hidden_series_effect() -> None:
    cfg = tiny_config(assets=10, weeks=2000)
    data = make_dataset("noise", 0, cfg)
    vol = cfg.controls.generator.daily_vol
    assert np.all(data.log_variance == 0)
    ret = data.industries.to_numpy()
    assert np.allclose(ret / data.eps, vol, rtol=1e-12, atol=0)
    assert abs(ret.std() / vol - 1) < 0.01
    # The macro slot of the unplanted datasets is exactly zero, and RF is zero.
    assert not data.macro.to_numpy().any() and not data.market["RF"].any()
    assert np.allclose(data.market["Mkt-RF"], ret.mean(axis=1), rtol=0, atol=1e-15)


def test_planted_variance_share_formula() -> None:
    cfg = tiny_config(assets=10, weeks=9000)
    gen = cfg.controls.generator
    s2 = gen.vol_innovation_sd**2 / (1 - gen.vol_persistence**2)
    gain = np.sqrt(gen.planted_variance_share / (1 - gen.planted_variance_share) * s2)
    # Formula: Var(g u) / (Var(a) + Var(g u)) = share, exactly, for the stationary variances.
    assert gain**2 / (s2 + gain**2) == pytest.approx(gen.planted_variance_share, abs=1e-15)
    data = make_dataset("planted_var", 0, cfg)
    b = data.log_variance
    ratio = np.mean((gain * data.u[:, None]) ** 2) / np.mean(b**2)
    assert ratio == pytest.approx(gen.planted_variance_share, abs=0.03)
    assert np.mean(b**2) == pytest.approx(s2 + gain**2, rel=0.2)
    assert np.var(data.u) == pytest.approx(1.0, rel=0.2)
    assert np.corrcoef(data.u[1:], data.u[:-1])[0, 1] == pytest.approx(
        gen.macro_driver_persistence, abs=0.03
    )
    first = make_dataset("planted_var", 0, tiny_config())
    assert first.log_variance.shape == (WARMUP + WEEKS + 2, 6)


def test_planted_drift_follows_the_zscore_formula() -> None:
    cfg = tiny_config()
    gen = cfg.controls.generator
    data = make_dataset("planted_alloc", 2, cfg)
    ret = data.industries.to_numpy()
    window = cfg.features.return_windows[1]
    for w in (4, 10, 77):
        decision = 5 * w + 4
        cum = np.array(
            [np.prod(1 + ret[decision - window + 1 : decision + 1, i]) - 1 for i in range(6)]
        )
        z = (cum - cum.mean()) / cum.std()
        expected = gen.planted_ic * gen.daily_vol * np.sqrt(5) * z
        assert np.allclose(data.drift[w], expected, rtol=1e-10, atol=1e-15)
        holding = slice(5 * w + 6, 5 * w + 11)
        assert np.allclose(
            (ret[holding] - data.drift[w] / 5) / data.eps[holding], gen.daily_vol, rtol=1e-10
        )
    assert np.all(planted_drift(ret[: window - 1], cfg) == 0)
    assert np.all(planted_drift(np.zeros((window + 3, 6)), cfg) == 0)


def test_planted_drift_uses_only_data_up_to_the_decision() -> None:
    cfg = tiny_config()
    shocks = draw_shocks(0, cfg)
    w = 30
    rng = np.random.default_rng(99)
    eps, eta, nu = shocks.eps.copy(), shocks.eta.copy(), shocks.nu.copy()
    eps[5 * w + 5 :] = 50 * rng.standard_normal(eps[5 * w + 5 :].shape)
    eta[w:] = rng.standard_normal(eta[w:].shape)
    nu[w:] = rng.standard_normal(nu[w:].shape)
    poisoned = Shocks(eps, eta, shocks.a0, nu, shocks.u0)
    base = generate("planted_alloc", shocks, cfg)
    other = generate("planted_alloc", poisoned, cfg)
    assert np.array_equal(base.drift[: w + 1], other.drift[: w + 1])
    assert np.array_equal(
        base.industries.to_numpy()[: 5 * w + 5], other.industries.to_numpy()[: 5 * w + 5]
    )
    assert not np.array_equal(base.drift[w + 1], other.drift[w + 1])


def test_calendar_and_panel_identities() -> None:
    cfg = tiny_config()
    gen = cfg.controls.generator
    for kind in KINDS:
        data = make_dataset(kind, 0, cfg)
        n_days = 5 * (gen.warmup_weeks + cfg.controls.weeks) + 11
        assert len(data.industries) == len(data.market) == n_days == len(data.eps)
        assert len(data.u) == gen.warmup_weeks + cfg.controls.weeks + 2
        index = data.industries.index
        assert index[0] == pd.Timestamp("2000-01-03") and (index.dayofweek < 5).all()
        assert list(data.industries.columns) == [f"S{i:02d}" for i in range(6)]
        assert data.macro.index.is_month_end.all() and data.macro.index[-1] >= index[-1]
        panel = build_synthetic_panel(data, cfg)
        week = np.arange(gen.warmup_weeks, gen.warmup_weeks + cfg.controls.weeks)
        assert np.array_equal(panel.decision_day, 5 * week + 4)
        assert np.array_equal(panel.exec_day, 5 * week + 5)
        assert np.array_equal(panel.exit_day, 5 * week + 10)
        assert (panel.n_days == 5).all() and panel.active.all()
        assert (
            panel.ret.shape == (cfg.controls.weeks, 6) and len(panel.x_asset) == cfg.controls.weeks
        )
        holding = data.industries.to_numpy()[5 * week[7] + 6 : 5 * week[7] + 11]
        assert np.allclose(panel.ret[7], np.prod(1 + holding, axis=0) - 1, rtol=1e-12, atol=0)


def test_macro_slot_holds_the_hidden_series_only_for_planted_var() -> None:
    cfg = tiny_config()
    dfy = cfg.macro.variables.index("dfy")
    window = slice(WARMUP, WARMUP + WEEKS)
    var = make_dataset("planted_var", 0, cfg)
    macro = build_synthetic_panel(var, cfg).x_macro_raw
    assert np.array_equal(macro[:, dfy], var.u[window])
    assert not np.delete(macro, dfy, axis=1).any()
    for kind in ("noise", "planted_alloc"):
        assert not build_synthetic_panel(make_dataset(kind, 0, cfg), cfg).x_macro_raw.any()
    # The frozen configuration is unchanged by the panel builder's copies.
    assert cfg.panel.min_active_assets == load_config().panel.min_active_assets
