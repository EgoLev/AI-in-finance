"""D-115 fixed allocator, control exclusions, and independent secondary inference."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from test_s5_controls import FAIL_P, NOISE_P, SPREAD, tiny_config, verdict_for
from test_s5_evaluate import build_runs, make_config, make_panel
from test_s5_runs import freeze_b, make_root, write_verdict

from aatc.study5 import controls, evaluate, runs, tuning
from aatc.study5.config import StudyConfig, load_config
from aatc.study5.tables import _plain
from aatc.study5.tasks import TUNED_TASKS, recipe_for, variant_spec
from aatc.study5.trainer import Recipe

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "field,value", [("rho", 0), ("rho", 0.02), ("epochs", 99), ("lr", 0), ("weight_decay", -0.1)]
)
def test_reject_invalid_fixed_recipe(field: str, value: float) -> None:
    data = load_config().model_dump()
    data["training"]["a1s"][field] = value
    with pytest.raises(ValidationError):
        StudyConfig.model_validate(data)


def test_fixed_recipe_and_architecture() -> None:
    config = load_config()
    assert recipe_for(config, "A1S") == Recipe(0.01, 0.0001, 100, 0.01)
    assert variant_spec(config, "A1S", 12) == variant_spec(config, "A1", 12)
    data = config.model_dump()
    data["training"]["tuned"]["A1"] = dict(lr=0.003, weight_decay=0.001, epochs=800, rho=0.0)
    assert recipe_for(StudyConfig.model_validate(data), "A1S") == recipe_for(config, "A1S")
    data["training"]["a1s"].update(lr=0.007, weight_decay=0.002, epochs=50, rho=0.03)
    changed = StudyConfig.model_validate(data)
    assert (
        recipe_for(changed, "A1S")
        == controls.control_recipe(changed, "A1S")
        == Recipe(0.007, 0.002, 50, 0.03)
    )
    assert controls.control_recipe(changed, "A1") == recipe_for(changed, "A1")
    assert "A1S" in config.controls.variants


def test_plans_include_only_registered_a1s_units() -> None:
    config = load_config()
    assert len(TUNED_TASKS) == len(config.training.tuned.model_dump()) == 8
    assert "A1S" not in TUNED_TASKS and "A1S" not in config.training.extension_tasks
    for units in (
        tuning.tuning_units(config),
        tuning.ext_units(config),
        runs.learning_curve_units(config),
    ):
        assert all(unit.task != "A1S" for unit in units)
    with pytest.raises(ValueError):
        tuning.tuning_units(config, ("A1S",))
    for units, folds in ((runs.pretest_units(config), 10), (runs.walkforward_units(config), 26)):
        secondary = [u for u in units if u.task == "A1S"]
        assert len(secondary) == folds * 5
        assert secondary == [replace(u, task="A1S") for u in units if u.task == "A1"]
    units = controls.controls_units(config)
    assert [u for u in units if u.task == "A1S"] == [
        replace(u, task="A1S") for u in units if u.task == "A1"
    ]


def test_epoch_zero_is_active_equal_weight() -> None:
    config = tiny_config()
    panel = controls.synthetic_panel("noise", 0, config)
    split = controls.split_rows(panel, config)
    zero = replace(recipe_for(config, "A1S"), epochs=0)
    weights = controls.allocator_weights("A1S", panel, split, config, zero, (0,))
    mask = torch.from_numpy(panel.active[split.test_rows])
    torch.testing.assert_close(
        weights, mask.double() / mask.sum(-1, keepdim=True), atol=1e-12, rtol=0
    )


def test_a1s_control_failure_excludes_only_a1s(tmp_path: Path) -> None:
    verdict = verdict_for(tmp_path / "synthetic", A1S=(FAIL_P, NOISE_P, SPREAD))
    assert controls.excluded_tasks(verdict) == ["A1S"]
    root = make_root(tmp_path)
    freeze_b(root)
    write_verdict(root, {"A1S": verdict["A1S"]["passed"]})
    checked = runs.prerequisites("pretest", root)
    assert checked.excluded == {"A1S"}
    for plan in (runs.pretest_units, runs.walkforward_units):
        assert "A1S" not in {u.task for u in plan(checked.config, checked.excluded)}


def test_paired_secondary_contrasts_and_holm() -> None:
    config = load_config()
    base = np.tile([0.0, 0.01], 4)
    shifts = np.repeat([-0.002, 0.001, 0.002, 0.003], 2)
    rf = np.zeros_like(base)
    paths = {
        name: evaluate.PathArrays(net, net, rf, rf)
        for name, net in (("B0", base), ("A1", base + 0.0015), ("A1S", base + shifts))
    }
    # Each draw resamples just one pair. Its variance cancels in both comparisons.
    idx = np.tile(np.arange(8).reshape(4, 2), (1, 4))
    family = evaluate.family_s(config, paths, rf, idx)
    assert set(family) == {"HS1", "HS2"}
    for name, baseline, offset, p in (("HS1", "B0", 0.0, 2 / 5), ("HS2", "A1", 0.0015, 3 / 5)):
        row = family[name]
        assert row["testable"] and row["baseline"] == baseline
        assert row["p"] == p and row["p_holm"] == 4 / 5
        expected = np.percentile(shifts[::2] - offset, [2.5, 97.5]) * config.calendar.annualization
        np.testing.assert_allclose([row["ci_low"], row["ci_high"]], expected, atol=1e-12)
        assert row["delta_ceq"] == evaluate.ceq_of(config, paths["A1S"].net) - evaluate.ceq_of(
            config, paths[baseline].net
        )
    no_a1 = evaluate.family_s(config, {k: v for k, v in paths.items() if k != "A1"}, rf, idx)
    assert no_a1["HS1"] == family["HS1"]
    assert not no_a1["HS2"]["testable"] and no_a1["HS2"]["p"] == config.inference.untestable_p


def test_primary_results_identical_and_secondary_exclusions(tmp_path: Path) -> None:
    config = make_config()
    panel = make_panel(config)
    build_runs(tmp_path / "with", config, panel)
    build_runs(tmp_path / "without", config, panel, skip=("A1S",))
    present = evaluate.evaluate_all(config, panel, tmp_path / "with")
    absent = evaluate.evaluate_all(config, panel, tmp_path / "without", excluded={"A1S"})
    for key in ("h1", "h2", "h3", "primary_holm"):
        assert json.dumps(_plain(present[key]), sort_keys=True) == json.dumps(
            _plain(absent[key]), sort_keys=True
        )
    for name in ("HS1", "HS2"):
        row = absent["secondary"][name]
        assert not row["testable"] and not row["reject"]
        assert row["p"] == row["p_holm"] == config.inference.untestable_p
    for table in ("summary", "by_year", "subperiods", "cost_sensitivity"):
        rows = [row for row in present["secondary"][table] if row["path"] == "A1S"]
        assert rows and all(row["arm"] == "secondary (pre-registered, D-115)" for row in rows)
        if table == "summary":
            assert "mean_l1_from_equal" in rows[0]
