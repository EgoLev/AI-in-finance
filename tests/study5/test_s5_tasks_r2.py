"""Regression tests for phase isolation, S5-4, and M4 probabilities."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from test_s5_tasks import FOLD_YEARS, TUNING_SIZE, fold_of, small_config, synthetic_frames

from aatc.study5 import panel as panel_module
from aatc.study5 import tasks
from aatc.study5.config import StudyConfig
from aatc.study5.units import Unit


@pytest.mark.parametrize("phase", ["pretest", "test"])
@pytest.mark.parametrize("field", ["active", "missing_count"])
def test_fold_s5_4_uses_industry_count(phase: str, field: str) -> None:
    config = small_config()
    ctx = tasks.make_context(
        config, panel_module.build_panel_from_frames(*synthetic_frames(), config)
    )
    fold = fold_of(ctx, phase)
    unit = Unit("A1", fold.year, "all", 0)
    assert config.panel.min_active_assets < config.data.industry_count
    tasks.fold_unit(unit, phase, ctx)
    values = getattr(ctx.panel, field).copy()
    values[fold.eval_rows[0], 0] = False if field == "active" else 1
    altered = replace(ctx, panel=replace(ctx.panel, **{field: values}))
    with pytest.raises(ValueError, match="S5-4"):
        tasks.fold_unit(unit, phase, altered)


def test_tuning_production_path_ignores_post_1989_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    data = small_config().model_dump(by_alias=True)
    data["split"]["first_train_year"] = 1987
    data["split"]["tuning"] = dict(
        inner_train_last_year=1988, validation_first_year=1989, validation_last_year=1989
    )
    data["split"]["pretest"].update(first_year=1990, last_year=1991)
    data["split"]["test"].update(first_year=1992, last_year=2000)
    config = StudyConfig.model_validate(data)
    frames = list(synthetic_frames())
    for frame in frames[:2]:
        frame.index = frame.index - pd.Timedelta(days=4748)
    frames[2].index = (frames[2].index.to_period("M") - 156).to_timestamp("M")
    # Include a 2000 observation, outside the validation settlement cutoff.
    future = pd.DataFrame([frames[0].iloc[-1]], index=[pd.Timestamp("2000-01-03")])
    frames[0] = pd.concat([frames[0], future])
    frames[1] = pd.concat([frames[1], pd.DataFrame([frames[1].iloc[-1]], index=future.index)])
    monkeypatch.setattr(tasks, "load_config", lambda *args: config)
    monkeypatch.setattr(tasks, "require_frozen", lambda *args: None)
    monkeypatch.setattr(tasks, "verify_freeze", lambda *args: None)
    monkeypatch.setattr(panel_module, "load_inputs", lambda *args: tuple(frames))
    unit = Unit("A1", 1989, TUNING_SIZE, 0)
    tasks.context.cache_clear()
    before, _ = tasks.dispatch(unit, "tuning")
    frames[0].loc[pd.Timestamp("2000-01-03"), "I0"] = np.inf
    frames[1].loc[pd.Timestamp("2000-01-03"), "RF"] = np.inf
    tasks.context.cache_clear()
    after, _ = tasks.dispatch(unit, "tuning")
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])
    tasks.context.cache_clear()


def test_m4_probabilities_match_classifier_and_mask_inactive() -> None:
    config = small_config()
    ctx = tasks.make_context(
        config, panel_module.build_panel_from_frames(*synthetic_frames(), config)
    )
    fold = fold_of(ctx, "pretest")
    active = ctx.panel.active.copy()
    active[fold.eval_rows[0], 0] = False
    ctx = replace(ctx, panel=replace(ctx.panel, active=active))
    unit = Unit("M4", FOLD_YEARS["pretest"], "all", 0)
    arrays, _ = tasks._compute(
        ctx, unit, fold.train_rows, fold.eval_rows, store_state=False, extra={}
    )
    prob = arrays["prob"]
    assert prob.shape == active[fold.eval_rows].shape and prob.dtype == np.float64
    assert ((prob > 0) & (prob < 1)).all()
    assert (prob[~active[fold.eval_rows]] == 0.5).all()
    recipe = tasks.recipe_for(config, "M4")
    fit = tasks._fit_allocator(
        ctx, "M4", fold.train_rows, fold.eval_rows, recipe, 0, [recipe.epochs]
    )
    model = tasks.Allocator(fit.spec)
    model.load_state_dict(fit.states[recipe.epochs])
    with torch.no_grad():
        expected = model.scores(fit.evaluation.x).sigmoid().numpy()
    np.testing.assert_array_equal(prob[active[fold.eval_rows]], expected[active[fold.eval_rows]])
