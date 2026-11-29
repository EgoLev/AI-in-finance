"""A1 shrinkage, tuning identifiers and recipe selection."""

import math

import pytest
import torch
from pydantic import ValidationError

from aatc.study5 import losses, tasks, tuning
from aatc.study5.config import StudyConfig, load_config
from aatc.study5.models import make_variant
from aatc.study5.simulator import get_simulator
from aatc.study5.trainer import Recipe, predict_weights, select_recipe_rho, train_allocator

pytestmark = pytest.mark.unit


def test_penalty_values_and_validation() -> None:
    weights = torch.tensor([[1, 9, 9], [0.5, 0.5, 9], [0.8, 0.2, 9]], dtype=torch.float64)
    mask = torch.tensor([[True, False, False], [True, True, False], [True, True, False]])
    assert losses.shrinkage_penalty(weights, mask).item() == pytest.approx(0.18 / 3)
    for bad_weights, bad_mask in (
        (weights.float(), mask),
        (weights, mask.float()),
        (weights[:, :2], mask),
        (weights, torch.zeros_like(mask)),
    ):
        with pytest.raises(ValueError):
            losses.shrinkage_penalty(bad_weights, bad_mask)


def test_allocator_rho() -> None:
    torch.manual_seed(4)
    x = torch.randn(40, 4, 2, dtype=torch.float64)
    mask = torch.ones(40, 4, dtype=torch.bool)
    ret = x[:, :, 0] * 0.03
    rf = torch.zeros(40, dtype=torch.float64)

    def fit(name: str, recipe: Recipe) -> tuple[object, dict]:
        spec = make_variant(name, 2, [5], 0.0, 1.0, 0.75)
        states = train_allocator(
            spec,
            x,
            mask,
            ret,
            rf,
            recipe,
            1,
            [30],
            kappa=0.0,
            lam=0.5,
            smooth_eps=1e-12,
            simulator=get_simulator(4),
            gamma=0.0,
            sharpe_eps=1e-12,
            annualization=52.0,
            grad_clip=1.0,
        )
        return spec, states

    spec, plain = fit("A1", Recipe(0.03, 0.0, 30))
    _, zero = fit("A1", Recipe(0.03, 0.0, 30, 0.0))
    _, shrunk = fit("A1", Recipe(0.03, 0.0, 30, 10.0))
    assert all(torch.equal(value, zero[30][key]) for key, value in plain[30].items())
    assert losses.shrinkage_penalty(
        predict_weights(spec, shrunk[30], x, mask), mask
    ) < losses.shrinkage_penalty(predict_weights(spec, plain[30], x, mask), mask)
    for name in ("M1", "M2", "M3"):
        with pytest.raises(ValueError):
            fit(name, Recipe(0.03, 0.0, 30, 1.0))
    for rho in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            fit("A1", Recipe(0.03, 0.0, 30, rho))


def test_config_sizes_and_selection() -> None:
    config = load_config()
    assert config.training.tuned.A1.rho == 0.0  # Freeze B: rho = 0 selected
    assert len(tuning.rho_units(config)) == 135
    assert len(tuning.ext_units(config)) == 189
    for rho in config.training.rho_grid:
        size = tasks.tuning_size(0.003, 0.001, rho)
        assert tasks.parse_tuning_recipe(size) == (0.003, 0.001, rho)
    assert tasks.parse_tuning_size(tasks.tuning_size(0.003, 0.001)) == (0.003, 0.001)
    for update in (
        {"rho_grid": [0.1]},
        {"rho_grid": [0, 0]},
        {"rho_grid": [0, 0.1, 0.01]},
        {"extension_tasks": ["A1"]},
    ):
        data = config.model_dump(by_alias=True)
        data["training"].update(update)
        with pytest.raises(ValidationError):
            StudyConfig.model_validate(data)
    data = config.model_dump(by_alias=True)
    data["training"]["tuned"]["M1"]["rho"] = 0.0
    with pytest.raises(ValidationError):
        StudyConfig.model_validate(data)
    table = {
        (0.1, 0.01, 0.0, 20): 1.0,
        (0.0, 0.03, 0.0, 20): 1.0,
        (0.1, 0.01, 0.0, 10): 1.0,
    }
    assert select_recipe_rho(table) == (Recipe(0.01, 0.0, 10, 0.1), False)
    with pytest.raises(ValueError):
        select_recipe_rho({(0.0, 0.01, 0.0, 10): math.nan})
