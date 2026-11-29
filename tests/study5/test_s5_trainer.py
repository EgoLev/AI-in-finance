import pytest
import torch

from aatc.study5 import losses
from aatc.study5.models import Allocator, ForecasterNet, make_variant
from aatc.study5.simulator import get_simulator
from aatc.study5.trainer import (
    Recipe,
    ensemble_log_variance,
    ensemble_weights,
    make_optimizer,
    predict_forecast,
    predict_weights,
    seed_everything,
    select_recipe,
    train_allocator,
    train_forecaster,
    train_static,
    validation_objective,
)

pytestmark = pytest.mark.unit


def _data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seed_everything(12)
    x = torch.randn(200, 20, 2, dtype=torch.float64)
    mask = torch.ones(200, 20, dtype=torch.bool)
    ret = 0.03 * x[:, :, 0] + 0.01 * torch.randn(200, 20, dtype=torch.float64)
    return x, mask, ret, torch.zeros(200, dtype=torch.float64)


def _train(name: str, checkpoints: list[int], seed: int = 9) -> tuple[object, dict]:
    x, mask, ret, rf = _data()
    spec = make_variant(name, 2, [5, 5], 0.2 if name == "M5a" else 0.0, 1.0, 0.75)
    labels = (ret > ret.median(dim=1, keepdim=True).values).double()
    states = train_allocator(
        spec,
        x,
        mask,
        ret,
        rf,
        Recipe(0.03, 0.0, 30),
        seed,
        checkpoints,
        kappa=0.0,
        lam=0.5,
        smooth_eps=1e-12,
        simulator=get_simulator(20),
        gamma=0.0001,
        sharpe_eps=1e-12,
        annualization=52.0,
        grad_clip=1.0,
        labels=labels,
    )
    return spec, states


def test_learning_and_other_losses() -> None:
    x, mask, ret, rf = _data()
    sim = get_simulator(20)
    spec, states = _train("A1", [0, 30])
    before = predict_weights(spec, states[0], x, mask)
    after = predict_weights(spec, states[30], x, mask)
    assert validation_objective(after, ret, 0.0, 0.5, 52.0, sim) < validation_objective(
        before, ret, 0.0, 0.5, 52.0, sim
    )
    for name in ("M1", "M2"):
        assert 30 in _train(name, [30])[1]
    spec, states = _train("M4", [0, 30])
    labels = (ret > ret.median(dim=1, keepdim=True).values).double()
    model = Allocator(spec)
    model.load_state_dict(states[0])
    before_bce = losses.bce_logits_loss(model.scores(x), labels, mask)
    model.load_state_dict(states[30])
    assert losses.bce_logits_loss(model.scores(x), labels, mask) < before_bce
    static = train_static(mask, ret, Recipe(0.01, 0.0, 2), 0.0, 0.5, 1e-12, sim, [0, 2])
    assert set(static) == {0, 2}
    assert rf.shape == (200,)


def test_checkpoints_and_dropout() -> None:
    spec, a = _train("M5a", [0, 10, 30])
    _, b = _train("M5a", [0, 10, 30])
    _, c = _train("M5a", [30])
    assert set(a) == {0, 10, 30}
    for epoch in a:
        for key in a[epoch]:
            assert torch.equal(a[epoch][key], b[epoch][key])
    for key in c[30]:
        assert torch.equal(a[30][key], c[30][key])
    x, mask, _, _ = _data()
    assert torch.equal(predict_weights(spec, a[30], x, mask), predict_weights(spec, a[30], x, mask))
    model = Allocator(spec)
    model.load_state_dict(a[30])
    model.train()
    assert not torch.equal(model.weights(x, mask), model.weights(x, mask))


def test_forecaster_learns() -> None:
    x, mask, _, _ = _data()
    h = torch.ones_like(mask, dtype=torch.float64)
    rv = torch.exp(0.7 * x[:, :, 0])
    model = ForecasterNet(2, [5, 5])
    states = train_forecaster(model, x, mask, rv, h, Recipe(0.03, 0.0, 60), 4, [0, 60], 1e-9, 1.0)
    a = losses.qlike_loss(rv, predict_forecast(states[0], x, h), 1e-9, mask)
    b = losses.qlike_loss(rv, predict_forecast(states[60], x, h), 1e-9, mask)
    assert b < a * 0.1
    assert len(make_optimizer(model, Recipe(0.01, 0.1, 1)).param_groups) == 1


def test_selection_validation_and_ensembles() -> None:
    table = {
        (0.02, 0.1, 10): 1.0,
        (0.01, 0.2, 10): 1.0,
        (0.01, 0.1, 10): 1.0,
        (0.001, 0.0, 20): 1.0,
    }
    assert select_recipe(table) == (Recipe(0.01, 0.1, 10), False)
    assert select_recipe({(0.1, 0.0, 20): 0.0, (0.1, 0.0, 10): 1.0})[1]
    w = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    r = torch.tensor([[0.1, 0.0], [0.3, 0.0]], dtype=torch.float64)
    assert validation_objective(w, r, 0.0, 0.5, 52.0, get_simulator(2)) == pytest.approx(
        52 * (-0.2 + 0.5 * 0.02), abs=1e-9
    )
    torch.testing.assert_close(ensemble_weights([w, w * 3]), w * 2)
    torch.testing.assert_close(
        ensemble_log_variance([torch.ones(1), torch.full((1,), 4.0)]), torch.full((1,), 2.0)
    )
