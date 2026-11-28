"""Unit functions on a small synthetic panel: contract arrays, determinism and causal row use."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from aatc.study5 import tasks
from aatc.study5.config import StudyConfig, load_config
from aatc.study5.folds import make_folds
from aatc.study5.panel import build_panel_from_frames
from aatc.study5.tasks import (
    ALLOCATOR_TASKS,
    TUNED_TASKS,
    Context,
    fold_unit,
    learning_curve_unit,
    make_context,
    parse_tuning_size,
    recipe_for,
    tuning_size,
    tuning_unit,
)
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit

N_ASSETS = 6
EMBARGO = 10
VALIDATION_YEAR = 2002
FOLD_YEARS = {"pretest": 2003, "test": 2005}
TUNING_SIZE = tuning_size(0.01, 0.0)


def small_config() -> StudyConfig:
    data = load_config().model_dump(by_alias=True)
    data["data"]["industry_count"] = N_ASSETS
    data["panel"].update(valid_lookback_days=5, min_active_assets=2)
    data["features"].update(
        return_windows=[1, 2, 3, 4],
        momentum_long={"window": 5, "skip": 2},
        volatility_windows=[2, 3],
        max_lookback_days=5,
        har_windows=[1, 2, 3],
        market={"return_window": 2, "volatility_window": 2},
    )
    data["split"].update(
        first_train_year=2000,
        tuning={
            "inner_train_last_year": 2001,
            "validation_first_year": VALIDATION_YEAR,
            "validation_last_year": VALIDATION_YEAR,
        },
        pretest={"first_year": 2003, "last_year": 2004, "annual_refits": True},
        test={"first_year": 2005, "last_year": 2006},
        embargo_trading_days=EMBARGO,
    )
    data["learning_curve"].update(sizes_years=[1, 2], seeds=[0, 1])
    data["network"]["hidden"] = [4, 4]
    data["family_m"].update(m5a_hidden=[3, 3], m5b_hidden=[5, 5])
    data["training"].update(
        epochs_grid=[2, 4],
        epochs_extension=6,
        lr_grid=[0.01, 0.03],
        weight_decay_grid=[0.0, 0.001],
        tuning_seeds=[0, 1],
        ensemble_seeds=[0, 1],
    )
    data["training"]["a1s"]["epochs"] = 2
    slot = {"lr": 0.03, "weight_decay": 0.001, "epochs": 3}
    data["training"]["tuned"] = dict.fromkeys(TUNED_TASKS, slot)
    data["training"]["tuned"]["A1"] = {**slot, "rho": 0.0}
    return StudyConfig.model_validate(data)


def synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2000-01-03", "2006-12-29")
    industry = pd.DataFrame(
        rng.normal(0.0004, 0.01, (len(dates), N_ASSETS)),
        index=dates,
        columns=[f"I{i}" for i in range(N_ASSETS)],
    )
    industry.iloc[:300, 5] = np.nan  # I5 joins the panel late
    industry.iloc[400:405, 3] = np.nan  # gap in the training history
    market = pd.DataFrame(
        {"Mkt-RF": rng.normal(0.0003, 0.008, len(dates)), "RF": 0.0001}, index=dates
    )
    months = pd.date_range("1999-06-30", "2006-12-31", freq="ME")
    macro = pd.DataFrame(
        rng.normal(size=(len(months), 3)), index=months, columns=["tms", "dfy", "dp"]
    )
    return industry, market, macro


@pytest.fixture(scope="module")
def ctx() -> Context:
    config = small_config()
    panel = build_panel_from_frames(*synthetic_frames(), config)
    return make_context(config, panel)


def fold_of(ctx: Context, phase: str):
    return next(f for f in ctx.folds[phase] if f.year == FOLD_YEARS[phase])


def test_tuning_size_roundtrip_is_a_valid_unit_size() -> None:
    size = tuning_size(0.001, 0.0001)
    assert size == "lr0p001_wd0p0001"
    assert Unit("A1", 1980, size, 0).unit_id == "A1/1980/lr0p001_wd0p0001_s0"
    assert parse_tuning_size(size) == (0.001, 0.0001)
    assert parse_tuning_size(tuning_size(0.01, 0.0)) == (0.01, 0.0)
    with pytest.raises(ValueError):
        parse_tuning_size("all")


def test_recipe_for_uses_a1_for_b2_and_refuses_unfilled(ctx: Context) -> None:
    assert recipe_for(ctx.config, "B2") == recipe_for(ctx.config, "A1")
    data = ctx.config.model_dump(by_alias=True)
    data["training"]["tuned"] = {
        task: {"lr": None, "weight_decay": None, "epochs": None} for task in TUNED_TASKS
    }
    data["training"]["tuned"]["A1"]["rho"] = None
    empty = StudyConfig.model_validate(data)
    with pytest.raises(ValueError, match="Freeze B"):
        recipe_for(empty, "A1")


def test_synthetic_panel_covers_late_and_missing_industries(ctx: Context) -> None:
    active = ctx.panel.active[fold_of(ctx, "pretest").train_rows]
    assert (~active).any() and active.any(axis=1).all()
    assert ctx.panel.active[fold_of(ctx, "test").eval_rows].all()
    assert len(ctx.folds["tuning"]) == 1


@pytest.mark.parametrize("task", TUNED_TASKS)
def test_tuning_unit_shapes_finite_and_deterministic(ctx: Context, task: str) -> None:
    unit = Unit(task, VALIDATION_YEAR, TUNING_SIZE, 1)
    arrays, meta = tuning_unit(unit, ctx)
    assert set(arrays) == {"epochs", "validation", "train_value"}
    np.testing.assert_array_equal(arrays["epochs"], [2, 4])
    assert arrays["epochs"].dtype == np.int64
    for key in ("validation", "train_value"):
        assert arrays[key].shape == (2,) and arrays[key].dtype == np.float64
        assert np.isfinite(arrays[key]).all()
    assert meta["lr"] == 0.01 and meta["weight_decay"] == 0.0 and meta["task"] == task
    again, meta_again = tuning_unit(unit, ctx)
    assert meta == meta_again
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], again[key])


def test_extended_tuning_reproduces_grid_and_refuses_other_tasks(ctx: Context) -> None:
    unit = Unit("M1", VALIDATION_YEAR, TUNING_SIZE, 1)
    original, _ = tuning_unit(unit, ctx)
    extended, meta = tuning_unit(unit, ctx, extended=True)
    np.testing.assert_array_equal(extended["epochs"], [2, 4, 6])
    for key in ("validation", "train_value"):
        np.testing.assert_allclose(extended[key][:-1], original[key], rtol=1e-9, atol=0)
    assert meta["kind"] == "tuning_ext"
    with pytest.raises(ValueError):
        tuning_unit(Unit("A1", VALIDATION_YEAR, TUNING_SIZE, 1), ctx, extended=True)


def test_rho_tuning_and_frozen_recipes(ctx: Context) -> None:
    size = tuning_size(0.01, 0.0, 0.01)
    arrays, meta = tuning_unit(Unit("A1", VALIDATION_YEAR, size, 1), ctx)
    np.testing.assert_array_equal(arrays["epochs"], [2, 4])
    assert meta["kind"] == "tuning_ext" and meta["rho"] == 0.01
    with pytest.raises(ValueError):
        tuning_unit(Unit("M1", VALIDATION_YEAR, size, 1), ctx)
    data = ctx.config.model_dump(by_alias=True)
    data["training"]["tuned"]["A1"]["rho"] = 0.01
    config = StudyConfig.model_validate(data)
    assert recipe_for(config, "A1").rho == 0.01
    assert recipe_for(config, "B2").rho == recipe_for(config, "M1").rho == 0.0


def test_tuning_unit_uses_inner_training_rows_and_settled_validation(ctx: Context) -> None:
    fold = ctx.folds["tuning"][0]
    panel = ctx.panel
    assert (panel.year[fold.train_rows] <= 2001).all()
    assert (panel.year[fold.eval_rows] == VALIDATION_YEAR).all()
    _, meta = tuning_unit(Unit("A1", VALIDATION_YEAR, TUNING_SIZE, 0), ctx)
    assert (meta["n_train"], meta["n_validation"]) == (len(fold.train_rows), len(fold.eval_rows))


@pytest.mark.parametrize(
    "unit",
    [
        Unit("A1", 2003, TUNING_SIZE, 0),  # not the first validation year
        Unit("A1", VALIDATION_YEAR, TUNING_SIZE, 2),  # not a tuning seed
        Unit("A1", VALIDATION_YEAR, tuning_size(0.5, 0.0), 0),  # not on the grid
        Unit("B2", VALIDATION_YEAR, TUNING_SIZE, 0),  # B2 is not tuned
    ],
)
def test_tuning_unit_rejects_units_outside_the_plan(ctx: Context, unit: Unit) -> None:
    with pytest.raises(ValueError, match="tuning unit"):
        tuning_unit(unit, ctx)


@pytest.mark.parametrize("phase", ["pretest", "test"])
@pytest.mark.parametrize("task", [*ALLOCATOR_TASKS, "B2"])
def test_allocator_fold_unit_contract(ctx: Context, task: str, phase: str) -> None:
    fold = fold_of(ctx, phase)
    arrays, meta = fold_unit(Unit(task, fold.year, "all", 0), phase, ctx)
    state = {key for key in arrays if key.startswith("state__")}
    expected = {"rows", "weights", "train_value"} | ({"prob"} if task == "M4" else set())
    assert set(arrays) - state == expected
    assert bool(state) == (task == "A1" and phase == "test")
    np.testing.assert_array_equal(arrays["rows"], fold.eval_rows)
    assert arrays["rows"].dtype == np.int64
    weights, active = arrays["weights"], ctx.panel.active[fold.eval_rows]
    assert weights.shape == (len(fold.eval_rows), N_ASSETS) and weights.dtype == np.float64
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    assert (weights[~active] == 0).all() and (weights[active] > 0).all()
    assert arrays["train_value"].shape == (1,) and np.isfinite(arrays["train_value"]).all()
    assert (meta["task"], meta["fold"], meta["phase"]) == (task, fold.year, phase)
    again, _ = fold_unit(Unit(task, fold.year, "all", 0), phase, ctx)
    np.testing.assert_array_equal(weights, again["weights"])


def test_state_arrays_only_for_a1_of_the_test_phase_and_roundtrip(ctx: Context, tmp_path) -> None:
    fold = fold_of(ctx, "test")
    a1, _ = fold_unit(Unit("A1", fold.year, "all", 0), "test", ctx)
    keys = sorted(k for k in a1 if k.startswith("state__"))
    assert keys and all(k.endswith(("weight", "bias")) for k in keys)
    for other, phase in (("M1", "test"), ("A1", "pretest")):
        arrays, _ = fold_unit(Unit(other, FOLD_YEARS[phase], "all", 0), phase, ctx)
        assert not any(k.startswith("state__") for k in arrays)
    unit = Unit("A1", fold.year, "all", 0)
    store = UnitStore(tmp_path)
    arrays, meta = fold_unit(unit, "test", ctx)
    store.write(unit, arrays, meta)
    read, read_meta = store.read(unit)
    assert read_meta == meta
    for key in arrays:
        np.testing.assert_array_equal(read[key], arrays[key])


def test_b2_is_seed_free_and_other_units_restrict_seeds(ctx: Context) -> None:
    year = FOLD_YEARS["test"]
    with pytest.raises(ValueError, match="seed"):
        fold_unit(Unit("B2", year, "all", 1), "test", ctx)
    with pytest.raises(ValueError, match="seed"):
        fold_unit(Unit("A1", year, "all", 7), "test", ctx)
    with pytest.raises(ValueError, match="not a fold unit"):
        fold_unit(Unit("A1", year, "5", 0), "test", ctx)
    with pytest.raises(ValueError, match="no test fold"):
        fold_unit(Unit("A1", 1999, "all", 0), "test", ctx)
    one, _ = fold_unit(Unit("A1", year, "all", 0), "test", ctx)
    two, _ = fold_unit(Unit("A1", year, "all", 1), "test", ctx)
    assert not np.array_equal(one["weights"], two["weights"])


@pytest.mark.parametrize("phase", ["pretest", "test"])
def test_forecaster_fold_unit_contract(ctx: Context, phase: str) -> None:
    fold = fold_of(ctx, phase)
    arrays, _ = fold_unit(Unit("F1", fold.year, "all", 0), phase, ctx)
    assert set(arrays) == {"rows", "h_har", "h_net", "train_value"}
    active = ctx.panel.active[fold.eval_rows]
    floor = ctx.config.forecaster.variance_floor
    for key in ("h_har", "h_net"):
        assert arrays[key].shape == (len(fold.eval_rows), N_ASSETS)
        assert np.isfinite(arrays[key]).all() and (arrays[key] >= floor).all()
        assert (arrays[key][~active] == floor).all()
    assert not np.array_equal(arrays["h_har"][active], arrays["h_net"][active])
    # Refit the HAR directly, independently of the task wrapper.
    from aatc.study5 import har

    panel = ctx.panel
    terms = np.where(panel.active[..., None], panel.har_raw, 0.0)
    model = har.fit_har(
        np.log(panel.rv[fold.train_rows]),
        terms[fold.train_rows],
        panel.active[fold.train_rows],
        floor,
        ctx.config.forecaster.har_min_rows_intercept,
    )
    h_har = np.where(active, har.har_variance(model, terms[fold.eval_rows]), floor)
    np.testing.assert_array_equal(arrays["h_har"], h_har)
    assert arrays["train_value"].shape == (1,) and arrays["train_value"][0] >= 0


def test_training_rows_respect_the_embargo_and_never_include_evaluation_rows(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[np.ndarray] = []
    original = tasks.fit_stats
    monkeypatch.setattr(
        tasks, "fit_stats", lambda panel, rows: (seen.append(rows), original(panel, rows))[1]
    )
    panel = ctx.panel
    for phase in ("pretest", "test"):
        fold = fold_of(ctx, phase)
        for task in ("A1", "A1S", "F1", "B2"):
            _, meta = fold_unit(Unit(task, fold.year, "all", 0), phase, ctx)
            limit = panel.decision_day[fold.eval_rows[0]] - EMBARGO
            assert meta["train_last_exit_day"] < limit
            assert meta["train_last_row"] < fold.eval_rows[0]
            assert meta["n_train"] == len(fold.train_rows)
        assert seen
        for rows in seen:
            np.testing.assert_array_equal(rows, fold.train_rows)
            assert not np.intersect1d(rows, fold.eval_rows).size
            assert (panel.exit_day[rows] < panel.decision_day[fold.eval_rows[0]] - EMBARGO).all()
        seen.clear()


def test_m4_labels_come_only_from_training_rows(
    ctx: Context, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[np.ndarray] = []
    original = tasks.direction_labels
    monkeypatch.setattr(
        tasks,
        "direction_labels",
        lambda panel, rows: (calls.append(rows), original(panel, rows))[1],
    )
    fold = fold_of(ctx, "test")
    fold_unit(Unit("M4", fold.year, "all", 0), "test", ctx)
    fold_unit(Unit("A1", fold.year, "all", 0), "test", ctx)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], fold.train_rows)
    assert not np.intersect1d(calls[0], fold.eval_rows).size


def test_m3_uses_regime_inputs_and_m5_variants_use_their_widths(ctx: Context) -> None:
    config = ctx.config
    assert tasks.variant_spec(config, "A1", 12).hidden == (4, 4)
    assert tasks.variant_spec(config, "A1", 12).dropout == 0.0
    assert tasks.variant_spec(config, "M5a", 12).hidden == (3, 3)
    assert tasks.variant_spec(config, "M5b", 12).hidden == (5, 5)
    assert tasks.variant_spec(config, "M5a", 12).dropout == config.family_m.dropout
    assert tasks.variant_spec(config, "M1", 12).hidden == (4, 4)
    assert tasks.variant_spec(config, "M4", 12).c == config.family_m.momentum_mapping_c
    assert tasks.variant_spec(config, "A1", 12).epsilon == config.network.epsilon


@pytest.mark.parametrize("task", ["A1", "F1"])
@pytest.mark.parametrize("years", [1, 2])
def test_learning_curve_unit_uses_last_allowed_weeks(ctx: Context, task: str, years: int) -> None:
    fold = fold_of(ctx, "test")
    unit = Unit(task, fold.year, str(years), 0)
    arrays, meta = learning_curve_unit(unit, ctx)
    weeks = years * ctx.config.learning_curve.weeks_per_year
    assert meta["kind"] == "learning_curve" and meta["n_train"] == weeks
    assert meta["train_last_row"] == fold.train_rows[-1]
    assert meta["train_first_row"] == fold.train_rows[-1] - weeks + 1
    limit = ctx.panel.decision_day[fold.eval_rows[0]] - EMBARGO
    assert meta["train_last_exit_day"] < limit
    np.testing.assert_array_equal(arrays["rows"], fold.eval_rows)
    expected = {"rows", "train_value"} | ({"weights"} if task == "A1" else {"h_har", "h_net"})
    assert set(arrays) == expected


def test_learning_curve_rejects_all_and_unlisted_sizes(ctx: Context) -> None:
    year = FOLD_YEARS["test"]
    for unit in (Unit("A1", year, "all", 0), Unit("A1", year, "3", 0), Unit("M1", year, "1", 0)):
        with pytest.raises(ValueError):
            learning_curve_unit(unit, ctx)
    with pytest.raises(ValueError, match="seed"):
        learning_curve_unit(Unit("A1", year, "1", 4), ctx)


def test_phases_match_make_folds(ctx: Context) -> None:
    for phase in ("pretest", "test"):
        expected = make_folds(ctx.panel, ctx.config, phase)
        assert [f.year for f in ctx.folds[phase]] == [f.year for f in expected]


def test_tuning_validation_is_independently_evaluated(ctx: Context) -> None:
    fold = ctx.folds["tuning"][0]
    unit = Unit("A1", VALIDATION_YEAR, TUNING_SIZE, 0)
    result, _ = tuning_unit(unit, ctx)
    recipe = tasks.Recipe(0.01, 0.0, 4)
    fit = tasks._fit_allocator(ctx, "A1", fold.train_rows, fold.eval_rows, recipe, 0, [2, 4])
    weights = tasks.predict_weights(fit.spec, fit.states[2], fit.evaluation.x, fit.evaluation.mask)
    expected = tasks.validation_objective(
        weights,
        fit.evaluation.ret,
        ctx.config.loss.kappa_bps / 10000,
        ctx.config.loss.lambda_,
        float(ctx.config.calendar.annualization),
        ctx.simulator,
    )
    assert result["validation"][0] == pytest.approx(expected, abs=1e-12)
    assert abs(result["train_value"][0] - expected) > 1e-9


@pytest.mark.parametrize("task", ["A1", "A1S", "M4", "F1"])
def test_evaluation_poison_cannot_change_training(ctx: Context, task: str) -> None:
    fold = fold_of(ctx, "pretest")
    replacements = {}
    for name in ("ret", "rv", "har_raw", "x_asset", "x_market_raw", "x_macro_raw"):
        value = getattr(ctx.panel, name).copy()
        value[fold.eval_rows] = 100000.0
        replacements[name] = value
    poisoned = replace(ctx, panel=replace(ctx.panel, **replacements))
    unit = Unit(task, fold.year, "all", 0)
    before, _ = fold_unit(unit, "pretest", ctx)
    after, _ = fold_unit(unit, "pretest", poisoned)
    np.testing.assert_array_equal(before["train_value"], after["train_value"])
    recipe = recipe_for(ctx.config, task)
    if task == "F1":
        a = tasks._fit_forecaster(ctx, fold.train_rows, fold.eval_rows, recipe, 0, [recipe.epochs])
        b = tasks._fit_forecaster(
            poisoned, fold.train_rows, fold.eval_rows, recipe, 0, [recipe.epochs]
        )
        torch.testing.assert_close(a.har_train, b.har_train, rtol=0, atol=0)
    else:
        a = tasks._fit_allocator(
            ctx, task, fold.train_rows, fold.eval_rows, recipe, 0, [recipe.epochs]
        )
        b = tasks._fit_allocator(
            poisoned, task, fold.train_rows, fold.eval_rows, recipe, 0, [recipe.epochs]
        )
        wa = tasks.predict_weights(a.spec, a.states[recipe.epochs], a.train.x, a.train.mask)
        wb = tasks.predict_weights(b.spec, b.states[recipe.epochs], b.train.x, b.train.mask)
        torch.testing.assert_close(wa, wb, rtol=0, atol=0)
    for key in a.states[recipe.epochs]:
        torch.testing.assert_close(
            a.states[recipe.epochs][key], b.states[recipe.epochs][key], rtol=0, atol=0
        )


@pytest.mark.parametrize("field", ["missing_count", "active"])
def test_test_fold_rejects_s5_4_violation(ctx: Context, field: str) -> None:
    fold = fold_of(ctx, "test")
    value = getattr(ctx.panel, field).copy()
    value[fold.eval_rows[0], 0] = 1 if field == "missing_count" else False
    altered = replace(ctx, panel=replace(ctx.panel, **{field: value}))
    with pytest.raises(ValueError, match="S5-4"):
        fold_unit(Unit("A1", fold.year, "all", 0), "test", altered)
