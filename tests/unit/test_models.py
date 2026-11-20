"""Architecture counts, exact residual initialization, optimizer groups and trainability."""

import pytest
import torch

from aatc.config import load_protocol
from aatc.models.residual import MODEL_NAMES, ResidualPolicy, feature_dimension
from aatc.training.loss import allocation_loss
from aatc.training.trainer import (
    make_optimizer,
    predict,
    seed_ensemble,
    seed_everything,
    train_model,
)

pytestmark = pytest.mark.unit


def inputs():
    generator = torch.Generator().manual_seed(12)
    x = torch.randn((6, 60, 35), generator=generator, dtype=torch.float64)
    Q = torch.softmax(torch.randn((6, 3, 4), generator=generator, dtype=torch.float64), -1)
    R = torch.randn((6, 4), generator=generator, dtype=torch.float64) * 0.02
    return x, Q, R


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shapes_counts_init_and_decay(name):
    config = load_protocol()
    seed_everything(7)
    b = torch.tensor([0.7, -0.3, 0.2], dtype=torch.float64)
    model = ResidualPolicy(name, b, config)
    x, _, _ = inputs()
    alloc = predict(model, x)
    assert alloc.shape == (6, 3) and torch.isfinite(alloc).all()
    torch.testing.assert_close(
        alloc.sum(-1), torch.ones(6, dtype=torch.float64), atol=1e-12, rtol=0
    )
    torch.testing.assert_close(alloc, b.softmax(-1).expand(6, -1), atol=0, rtol=0)
    assert all(parameter.dtype == torch.float64 for parameter in model.parameters())
    expected = {
        "linear": 108,
        "mlp": 1251,
        "transformer": 12800,
        "linear_flat": 6303,
        "mlp_flat": 16835,
        "lstm": 9987,
    }
    count = sum(p.numel() for p in model.parameters())
    assert abs(count - expected[name]) / expected[name] <= 0.01
    optimizer = make_optimizer(model, config)
    grouped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert grouped == {id(p) for p in model.g.parameters()}
    assert not model.b_star.requires_grad and id(model.b_star) not in grouped
    assert not model.a_star.requires_grad and id(model.a_star) not in grouped
    selected = getattr(config.training.optimizers, name)
    decay = selected.weight_decay if selected is not None else config.training.weight_decay
    rate = selected.lr if selected is not None else config.training.lr
    assert all(group["weight_decay"] == decay for group in optimizer.param_groups)
    assert all(group["lr"] == rate for group in optimizer.param_groups)
    assert feature_dimension(config) == 35


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.slow
@pytest.mark.integration
def test_deterministic_training_and_gradients(name):
    config = load_protocol()
    x, Q, R = inputs()
    b = torch.zeros(3, dtype=torch.float64)
    a = train_model(name, b, x, Q, R, config, lambda_=0.5, epochs=3, seed=8)
    same = train_model(name, b, x, Q, R, config, lambda_=0.5, epochs=3, seed=8)
    for key in a.state_dict():
        torch.testing.assert_close(a.state_dict()[key], same.state_dict()[key], atol=0, rtol=0)
    a.zero_grad()
    allocation_loss(a(x), Q, R, config, 0.5).backward()
    for name_, parameter in a.named_parameters():
        assert parameter.grad is not None, name_
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0, name_
    if name in ("mlp", "mlp_flat", "transformer", "lstm"):
        different = train_model(name, b, x, Q, R, config, lambda_=0.5, epochs=3, seed=9)
        assert any(
            not torch.equal(left, right)
            for left, right in zip(a.parameters(), different.parameters(), strict=True)
        )


def test_seed_ensemble_is_mean():
    a = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64)
    b = torch.tensor([[0.4, 0.5, 0.1]], dtype=torch.float64)
    torch.testing.assert_close(seed_ensemble([a, b]), (a + b) / 2, atol=0, rtol=0)
    with pytest.raises(ValueError):
        seed_ensemble([])


@pytest.mark.parametrize("name", ["transformer", "lstm"])
def test_sequence_batch_independence_with_nonzero_head(name):
    config = load_protocol()
    seed_everything(9)
    model = ResidualPolicy(name, torch.zeros(3, dtype=torch.float64), config)
    last = [m for m in model.g.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.normal_(0, 0.01)
    x, _, _ = inputs()
    batch = predict(model, x)
    for i in range(len(x)):
        torch.testing.assert_close(
            predict(model, x[i : i + 1]), batch[i : i + 1], atol=1e-12, rtol=0
        )
