"""Small, hand-checkable post-hoc analyses without access to official runs."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_s5_evaluate import make_config, make_panel

from aatc.study5 import bundle
from aatc.study5 import evaluate as ev
from aatc.study5 import posthoc as p
from aatc.study5.bundle import TuningValues
from aatc.study5.config import StudyConfig
from aatc.study5.family_l_config import load_family_l_config
from aatc.study5.folds import Fold
from aatc.study5.panel import Panel

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def config():
    return make_config()


@pytest.fixture(scope="module")
def panel(config):
    return make_panel(config)


@pytest.fixture(scope="module")
def l_config():
    return load_family_l_config(ROOT / "configs/study5_family_l.yaml")


def path(net, gross=None):
    net = np.asarray(net, dtype=np.float64)
    return ev.PathArrays(net, net if gross is None else np.array(gross), net * 0, net * 0)


def test_precision_draws_and_mde(config, l_config):
    a, b = path([0.03, 0, 0.03, 0]), path([0.01, 0, 0.01, 0])
    paths = {name: a if name == "A1" else b for name in p.MODELS}
    indices = np.array([[0, 0, 2, 2], [1, 3, 1, 3]])
    h2 = {
        "dm_mean": 0.1,
        "dm_hac_se": 0.2,
        "r2_ci_low": -0.1,
        "r2_ci_high": 0.2,
        "r2_oos_log_variance": 0.05,
    }
    slopes = np.array([-0.03, -0.01])
    rows = p.precision(config, l_config, paths, indices, h2, slopes, slopes, (-0.02, -0.02))
    assert len(rows) == 18
    h1 = rows[0]
    assert h1["family_size"] == 3
    assert h1["se"] == pytest.approx(52 * 0.02 / math.sqrt(2))
    assert h1["ci_low"] == pytest.approx(52 * 0.02 * 0.025)
    assert h1["ci_high"] == pytest.approx(52 * 0.02 * 0.975)
    assert p.minimum_detectable_effect(0.2, 0.05) == pytest.approx(
        (1.6449 + 0.8416) * 0.2, abs=1e-5
    )
    assert rows[1]["se"] == 0.2
    assert rows[1]["ci_estimand"] == rows[1]["estimand"]
    assert rows[1]["ci_low"] == pytest.approx(0.1 - 1.959964 * 0.2)
    assert rows[1]["registered_r2_ci_low"] == -0.1
    assert rows[1]["registered_r2_ci_high"] == 0.2
    assert rows[2]["se"] == pytest.approx(0.02 / math.sqrt(2))
    assert rows[3]["mde_holm_first_step"] == rows[3]["mde_alpha"]


def test_har_diagnostic_fits_are_training_only(config: StudyConfig, panel: Panel) -> None:
    split = len(panel.year) // 2
    train = np.flatnonzero(panel.exit_day < panel.decision_day[split])
    fold = Fold(2000, train, np.arange(split, len(panel.year)))
    panel = replace(
        panel,
        daily_returns=panel.daily_returns.copy(),
        har_raw=panel.har_raw.copy(),
        missing_count=np.zeros_like(panel.missing_count),
        rv=panel.rv.copy(),
    )
    (relative_row, industry), (relative_floor_row, floor_industry) = np.argwhere(
        panel.active[train]
    )[:2]
    row, floor_row = train[relative_row], train[relative_floor_row]
    panel.daily_returns[panel.decision_day[row], industry] = 0
    panel.har_raw[row, industry, 0] = math.log(config.forecaster.variance_floor)
    panel.missing_count[row, industry] = 1
    panel.rv[floor_row, floor_industry] = config.forecaster.variance_floor
    eval_row, eval_industry = np.argwhere(panel.active[fold.eval_rows])[0]
    panel.missing_count[fold.eval_rows[eval_row], eval_industry] = 3

    result = p.har_input_diagnostics(config, panel, fold)
    assert result["training"]["zero_cells"] == 1
    assert result["missing_active_cells_training"] == 1
    assert result["missing_days_training"] == 1
    assert result["missing_active_cells_1990_2025_training"] == 1
    assert result["floor_or_missing_active_cells_training"] == 2
    assert result["variant_missing_gt0"]["cells"] == 1
    assert result["variant_missing_or_floor"]["cells"] == 2
    assert result["missing_active_cells"] == [
        {
            "decision_date": str(panel.decision_date[row])[:10],
            "industry": panel.industries[industry],
            "missing_days": 1,
            "missing": True,
            "rv_at_floor": False,
        },
        {
            "decision_date": str(panel.decision_date[floor_row])[:10],
            "industry": panel.industries[floor_industry],
            "missing_days": 0,
            "missing": False,
            "rv_at_floor": True,
        },
    ]
    assert result["log_floor"] == pytest.approx(math.log(config.forecaster.variance_floor))
    poisoned = replace(panel, rv=panel.rv.copy(), missing_count=panel.missing_count.copy())
    poisoned.rv[fold.eval_rows] *= 100
    poisoned.missing_count[fold.eval_rows] += 10
    assert p.har_input_diagnostics(config, poisoned, fold) == result
    assert result["training_only"]
    assert result["training"]["zero_cells"] <= result["training"]["active_cells"]
    with pytest.raises(ValueError, match="overlap"):
        p.har_input_diagnostics(config, panel, Fold(2000, fold.eval_rows, fold.train_rows))


def test_f1_ensemble_scores_saved_forecasts(config, panel):
    rows = np.arange(len(panel.year))
    forecast = np.maximum(panel.rv, config.forecaster.variance_floor)
    seeds = np.stack([forecast * 0.5, forecast * 1.5])
    result = p.forecast_ensemble_diagnostics(config, panel, rows, seeds, forecast * 2)
    # Arithmetic ensembling recovers this constructed target exactly; geometric does not.
    assert result["arithmetic_qlike"] == pytest.approx(0, abs=1e-12)
    assert result["geometric_qlike"] > result["arithmetic_qlike"]
    assert result["seed_mean"] == pytest.approx(np.mean(result["individual_seed_qlike"]))
    assert result["requires_refit"] is False
    with pytest.raises(ValueError, match="positive"):
        p.forecast_ensemble_diagnostics(config, panel, rows, seeds * 0, forecast)


def test_risk_aversion_and_levered_b0(config):
    base, arm = path([0.01, 0.03, 0.05]), path([0, 0.04, 0.08])
    rows = p.risk_aversion(
        config,
        {"B0": base, "A1": arm},
        {"A1": np.tile([0.75, 0.25], (3, 1))},
        np.full(3, 0.01),
    )
    a1, levered = rows[2:]
    assert a1["ceq_gamma_1"] == pytest.approx(52 * (0.04 - 0.5 * 0.04**2))
    assert a1["ceq_gamma_5"] == pytest.approx(52 * (0.04 - 2.5 * 0.04**2))
    assert a1["mean_max_weight"] == 0.75
    assert a1["mean_effective_holdings"] == pytest.approx(1.6)
    assert levered["leverage"] == pytest.approx(2)
    assert levered["annualized_vol"] == pytest.approx(a1["annualized_vol"])
    assert levered["ceq_gamma_1"] == pytest.approx(52 * (0.05 - 0.5 * 0.04**2))


def test_yearly_and_subpath_deltas(config):
    changes = np.arange(1, 9) * 0.001
    base = np.tile([-0.01, 0.01, 0, 0], 8)
    arm = base + np.repeat(changes, 4)
    paths = {"B0": path(base), **{name: path(arm) for name in ("A1", "A1S", "M5a", "L1")}}
    years = np.repeat([2000, 2001, 2002, 2003, 2008, 2009, 2010, 2011], 4)
    yearly, summary = p.yearly_vs_equal(config, paths, years)
    np.testing.assert_allclose([r["delta_ceq"] for r in yearly[:8]], 52 * changes)
    assert summary[0]["positive_years"] == 8
    assert summary[0]["mean_excluding_best_3"] == pytest.approx(52 * 0.003)
    assert summary[1]["median_yearly_delta_ceq"] == pytest.approx(52 * 0.0025)
    expected = 52 * (0.0025 - np.var(np.repeat(changes[:4], 4), ddof=1) / 2)
    assert summary[1]["subpath_delta_ceq"] == pytest.approx(expected)
    assert summary[1]["subpath_ci_low"] < expected < summary[1]["subpath_ci_high"]


def test_phase_comparison_and_cost_drag(config):
    base = np.array([-0.02, -0.01, 0.01, 0.02])
    paths = {
        "pretest": {"B0": path(base), "A1": path(base + 0.001, base + 0.003)},
        "test": {"B0": path(base), "A1": path(base + 0.002, base + 0.004)},
    }
    indices = {phase: np.array([[0, 1, 2, 3], [3, 3, 2, 1]]) for phase in paths}
    rf = {phase: np.zeros(4) for phase in paths}
    pre, test, diff = p.pretest_vs_test(config, paths, rf, indices)
    assert pre["delta_ceq"] == pytest.approx(52 * 0.001)
    assert test["ci_low"] == pytest.approx(52 * 0.002)
    assert test["p_ceq_one_sided"] == test["p_sharpe_one_sided"] == pytest.approx(1 / 3)
    assert diff["delta_sharpe"] == pytest.approx(math.sqrt(52) * 0.001 / base.std(ddof=1))
    assert diff["delta_ceq"] == pytest.approx(52 * 0.001)
    pre, test = p.gross_vs_net(config, paths, indices)
    assert pre["cost_drag_ceq"] == pytest.approx(52 * 0.002)
    assert test["gross_edge_share_consumed"] == pytest.approx(0.5)
    paths["test"]["A1"] = path(base - 0.001)
    assert p.gross_vs_net(config, paths, indices)[1]["gross_edge_share_consumed"] is None


def test_seed_dispersion(config):
    base = np.array([-0.01, 0.01, 0])
    series = {
        "net_return": np.array([base, base + 0.02]),
        "max_weight": np.tile([[0.4], [0.6]], (1, 3)),
        "turnover": np.tile([[0.1], [0.2]], (1, 3)),
    }
    one, two, ensemble, summary = p.seed_dispersion(
        config,
        "A1",
        (0, 1),
        series,
        path(base + 0.005),
        np.full((3, 2), 0.5),
        np.zeros(3),
        ev.ceq_of(config, base),
    )
    assert two["ceq"] - one["ceq"] == pytest.approx(52 * 0.02)
    assert ensemble["seed_count"] == 2
    assert summary["ceq_sd"] == pytest.approx(52 * 0.02 / math.sqrt(2))
    assert summary["ceq_ensemble_minus_seed_mean"] == pytest.approx(-52 * 0.005)
    assert summary["delta_ceq_vs_b0_min"] == 0
    assert summary["delta_ceq_vs_b0_max"] == pytest.approx(52 * 0.02)


def test_seed_series_from_synthetic_bundle(tmp_path):
    rows = np.array([2, 3, 4])
    seed_values = np.array([[0.01, 0.02, 0.03], [-0.02, 0.01, 0.04]])
    payload = {
        "net_return": seed_values,
        "turnover": np.zeros((2, 3)),
        "max_weight": np.full((2, 3), 0.5),
        "top3_weight": np.ones((2, 3)),
        "effective_n": np.full((2, 3), 2.0),
    }
    archive = tmp_path / bundle._seed_path("walkforward", "A1")
    archive.parent.mkdir(parents=True)
    bundle._save_arrays(archive, payload)
    bundle._finish_manifest(
        tmp_path,
        {
            "schema": bundle.SCHEMA,
            "repository_git_sha": "a" * 40,
            "files": bundle._inventory(tmp_path),
        },
    )
    source = bundle.BundleSource(tmp_path)
    output = ev.TaskOutputs(
        "A1", (2000,), (0, 1), rows, np.repeat(2000, 3), None, None, None, None, {}
    )
    np.testing.assert_array_equal(
        source.seed_series("walkforward", output)["net_return"], seed_values
    )
    with pytest.raises(ValueError, match="invalid seed diagnostics"):
        source.seed_series("walkforward", replace(output, seeds=(0,)))


def test_train_validation_signs_and_baseline(config, panel):
    training = Fold(1980, np.arange(4), np.arange(4, 8))
    ret = panel.ret.copy()
    ret[training.train_rows] = 0.01
    ret[training.eval_rows] = 0.02
    panel = replace(panel, ret=ret, active=np.ones_like(panel.active))
    models = {name: path([0.01, 0.01]) for name in ("B0", "B2", "A1", "L1")}
    tuning = {
        "A1": TuningValues("tuning", "a", (0, 1), (-0.2, -0.3), (-0.3, -0.4), 800),
        "L1": TuningValues("tuning_l", "b", (0,), (-0.1,), None, None),
    }
    rows = p.train_val_pretest_test(
        config, panel, training, tuning, {"pretest": models, "test": models}
    )
    b0, b2, a1, l1 = rows
    assert b0["inner_train_ceq"] == pytest.approx(52 * 0.01)
    assert b0["validation_ceq"] == pytest.approx(52 * 0.02)
    assert b2["validation_ceq"] is None
    assert a1["inner_train_ceq"] == pytest.approx(0.35)
    assert a1["validation_ceq"] == pytest.approx(0.25)
    assert l1["inner_train_ceq"] is None
    assert l1["validation_ceq"] == pytest.approx(0.1)


def test_har_smearing_reconstruction_and_failure(config, panel):
    train, test = np.arange(4), np.arange(4, 8)
    rv = np.ones_like(panel.rv)
    rv[train[::2]] = 0.5
    rv[train[1::2]] = 2.0
    rv[test] = 2.0
    panel = replace(
        panel, rv=rv, active=np.ones_like(panel.active), har_raw=np.zeros_like(panel.har_raw)
    )
    h_f1 = np.full_like(rv[test], 1.5)
    h_har = np.full_like(rv[test], 1.25)
    expected = 1 - (math.log(2 / 1.5) / math.log(2 / 1.25)) ** 2
    fold = Fold(2000, train, test)
    summary, detail = p.f1_logvar(config, panel, [fold], test, h_f1, h_har, expected)
    assert detail["mean_log_smearing"] == pytest.approx(math.log(1.25))
    assert detail["max_relative_refit_error"] < 1e-10
    assert summary["r2_f1_vs_smeared"] == pytest.approx(expected)
    assert summary["r2_f1_vs_unsmeared"] == pytest.approx(
        1 - (math.log(2 / 1.5) / math.log(2)) ** 2
    )
    assert summary["mean_weekly_qlike_unsmeared"] == pytest.approx(1 - math.log(2))
    bad = np.full_like(h_har, 1.4)
    wrong = 1 - (math.log(2 / 1.5) / math.log(2 / 1.4)) ** 2
    stopped, detail = p.f1_logvar(config, panel, [fold], test, h_f1, bad, wrong)
    assert stopped["failed_fold"] == 2000
    assert "r2_f1_vs_unsmeared" not in stopped
    assert detail["max_relative_refit_error"] == pytest.approx(0.15 / 1.4)


def test_crash_weeks_and_signed_tail_shares():
    dates = np.arange("2000-01-01", "2000-01-26", dtype="datetime64[D]")
    q = np.arange(1.0, 26)
    rows = p.f1_crash_weeks(dates, q, q[::-1] * 2)
    assert rows[0]["date"] == "2000-01-25"
    assert rows[0]["qlike_f1_minus_har"] == -23
    assert rows[15]["share_total_har"] == pytest.approx(115 / 325)
    assert rows[15]["share_total_f1_minus_har"] == pytest.approx(-85 / 325)
    assert rows[18]["date"] == "2000-01-01"


def test_yearly_slope_sensitivity():
    slopes = {2000: -2.0, 2001: -1.0, 2002: 0.0}
    curve = [
        {"year": year, "training_years": size, "dQ": 3 + slope * math.log2(size)}
        for year, slope in slopes.items()
        for size in (1, 2, 4)
    ]
    result = p.h4_sensitivity(slopes, curve, -1.0)
    for key in ("H3", "H4"):
        assert result[key]["sd"] == 1
        assert result[key]["se"] == pytest.approx(1 / math.sqrt(3))
        assert result[key]["df"] == 2
        assert result[key]["p_t_one_sided_negative"] == pytest.approx((1 - math.sqrt(3 / 5)) / 2)
        assert result[key]["p_sign_one_sided_negative"] == 0.5


def test_family_l_rank_tilt_and_ridge(config, panel, l_config):
    row = p.family_l_mapping([5], 4.0)[0]
    assert row["positive_weights"] == 3
    assert row["zero_weights"] == 2
    assert row["max_weight"] == pytest.approx(8 / 15)
    assert row["min_weight"] == 0
    assert row["effective_holdings"] == pytest.approx(75 / 31)
    assert row["l1_from_equal"] == pytest.approx(14 / 15)
    ranks = p.ridge_rank_decomposition(
        np.array([[0.0, 2.0], [0.0, 2.0]]),
        np.array([-2.0, 2.0]),
        np.ones((2, 2), dtype=bool),
    )
    assert ranks["spearman_full_vs_asset_mean"] == 1
    assert ranks["weeks_identical_ranks"] == 2
    assert ranks["variance_within_week"] == 1
    assert ranks["common_variance_share_of_between_week"] == 1
    assert ranks["common_variance_share_of_total"] == pytest.approx(0.8)

    train, test = np.arange(4), np.arange(4, 8)
    x_asset = np.zeros_like(panel.x_asset)
    scores = np.tile(np.arange(len(panel.industries)), (len(x_asset), 1)).astype(float)
    x_asset[..., 0] = scores
    active = np.ones_like(panel.active)
    synthetic = replace(panel, active=active, ret=0.01 * scores, x_asset=x_asset)
    w = p.rank_tilt_allocate(scores[test], active[test], l_config.allocation.tilt_strength)
    real_code = p.family_l_ridge_cancellation(synthetic, Fold(2000, train, test), l_config, w)
    assert real_code["max_abs_stored_weight_difference"] == 0
    assert real_code["evaluation"]["spearman_full_vs_asset_mean"] == 1


def test_b2_reproduction_and_training_only(config, panel):
    train, test = np.arange(4), np.arange(4, 8)
    ret = np.full_like(panel.ret, np.nan)
    ret[train] = np.array([-0.02, 0.01, 0.02, 0.03])[:, None]
    panel = replace(panel, active=np.ones_like(panel.active), ret=ret)
    equal = np.full((len(test), ret.shape[1]), 1 / ret.shape[1])
    fold = Fold(config.split.test.first_year, train, test)
    result = p.b2_convergence(config, panel, fold, equal)
    expected = -52 * (ret[train, 0].mean() - 0.5 * ret[train, 0].var(ddof=1))
    assert result["max_abs_stored_weight_difference"] < 1e-12
    assert result["frozen"]["training_negative_ceq_exact_cost"] == pytest.approx(expected)
    assert result["converged"]["training_negative_ceq_exact_cost"] == pytest.approx(expected)
    assert result["converged"]["mean_l1_from_frozen"] < 1e-12
    assert result["gradient_target_met"]
    assert result["requires_refit"]


def test_function_level_output_determinism(tmp_path):
    # The bundle integration fixture excludes M5b and L3 and has no matching saved refits.
    def emit(out):
        return p.write_posthoc(
            out,
            {
                "family_l_mapping.csv": p.family_l_mapping([5, 20], 4.0),
                "family_l_ridge_cancellation.json": {
                    "synthetic": p.ridge_rank_decomposition(
                        np.array([[0.0, 1.0], [0.0, 1.0]]),
                        np.array([1.0, 2.0]),
                        np.ones((2, 2), dtype=bool),
                    )
                },
            },
            {"bundle_manifest_sha256": "saved"},
        )

    a, b = tmp_path / "a", tmp_path / "b"
    assert emit(a) == emit(b)
    manifest = json.loads((a / "posthoc_manifest.json").read_bytes())
    for file in a.iterdir():
        assert file.read_bytes() == (b / file.name).read_bytes()
        if file.name != "posthoc_manifest.json":
            assert (
                manifest["files"][file.name]["sha256"]
                == hashlib.sha256(file.read_bytes()).hexdigest()
            )
    assert p.LABEL in (a / "family_l_mapping.csv").read_text(encoding="utf-8")
    assert manifest["label"] == p.LABEL
    assert manifest["files"]["family_l_ridge_cancellation.json"]["requires_refit"] is True


@pytest.mark.parametrize("out", ["configs", "results/study5/final_future", "bundle/child"])
def test_cli_guard_protects_inputs(tmp_path, out):
    with pytest.raises(ValueError, match="separate from inputs"):
        p.run_posthoc(tmp_path, tmp_path / "bundle", tmp_path / out)
