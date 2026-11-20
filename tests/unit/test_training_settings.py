"""Frozen per-model optimizer settings and explicit dev calibration overrides."""

import pytest
import torch

from aatc.config import OptimizerConfig, load_protocol
from aatc.models.residual import ResidualPolicy
from aatc.training.trainer import make_optimizer

pytestmark = pytest.mark.unit


def test_frozen_per_model_optimizer_and_explicit_calibration_override():
    config = load_protocol()
    selected = OptimizerConfig(lr=1e-4, weight_decay=1e-4)
    config = config.model_copy(
        update={
            "training": config.training.model_copy(
                update={
                    "optimizers": config.training.optimizers.model_copy(update={"linear": selected})
                }
            )
        }
    )
    model = ResidualPolicy("linear", torch.zeros(3, dtype=torch.float64), config)
    group = make_optimizer(model, config).param_groups[0]
    assert group["lr"] == selected.lr and group["weight_decay"] == selected.weight_decay
    overridden = make_optimizer(model, config, lr=1e-2, weight_decay=1e-2).param_groups[0]
    assert overridden["lr"] == 1e-2 and overridden["weight_decay"] == 1e-2
