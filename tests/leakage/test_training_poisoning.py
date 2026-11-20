"""Training parameters and predictions must ignore all data beyond a fold's train end."""

import pandas as pd
import pytest
import torch
from conftest import poison_after

from aatc.config import load_protocol
from aatc.features.daily import daily_features
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs
from aatc.models.static import fit_static
from aatc.schedule import build_schedule, holding_period_returns
from aatc.strategies.sleeves import sleeve_tensor
from aatc.training.trainer import predict, train_model

pytestmark = [pytest.mark.leakage, pytest.mark.slow]


def test_future_poisoning_training(synthetic_market):
    config = load_protocol()
    config = config.model_copy(
        update={
            "training": config.training.model_copy(
                update={
                    "static_optimal": config.training.static_optimal.model_copy(
                        update={"steps": 10}
                    )
                }
            )
        }
    )
    market = synthetic_market(0)
    train_end = pd.Timestamp("2011-12-30")
    models, paths = [], []
    for source in [market, poison_after(market, train_end, 8)]:
        schedule = build_schedule(source.calendar, 4)
        schedule = schedule.loc[schedule["evaluable"] & (schedule["exit"] <= train_end)]
        daily = daily_features(source, config)
        normalizer = Normalizer.fit(daily, train_end, config.features.zscore_clip)
        inputs = build_inputs(
            normalizer.transform(daily),
            pd.DatetimeIndex(schedule["decision"]),
            config.features.lookback_days,
        )
        selected = schedule.loc[schedule["decision"].isin(inputs.decisions)]
        Q = torch.tensor(sleeve_tensor(source, inputs.decisions, config))
        R = torch.tensor(holding_period_returns(source, selected))
        x = torch.tensor(inputs.sequences)
        b = fit_static(Q, R, config, 0.5)
        model = train_model("mlp", b, x, Q, R, config, lambda_=0.5, epochs=3, seed=0)
        models.append(model)
        paths.append(predict(model, x))
    for key in models[0].state_dict():
        torch.testing.assert_close(
            models[0].state_dict()[key], models[1].state_dict()[key], atol=0, rtol=0
        )
    torch.testing.assert_close(paths[0], paths[1], atol=0, rtol=0)
