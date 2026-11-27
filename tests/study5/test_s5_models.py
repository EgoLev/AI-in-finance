import pytest
import torch

from aatc.study5.models import (
    VARIANTS,
    Allocator,
    ForecasterNet,
    StaticLogits,
    make_variant,
    masked_softmax_weights,
)
from aatc.study5.trainer import Recipe, make_optimizer

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", VARIANTS)
def test_initial_allocations(name: str) -> None:
    model = Allocator(make_variant(name, 2, [4, 4], 0.2, 1.0, 0.75))
    x = torch.randn(2, 3, 2, dtype=torch.float64)
    mask = torch.tensor([[True, False, True], [True, True, True]])
    expected = mask.double() / mask.sum(-1, keepdim=True)
    torch.testing.assert_close(model.weights(x, mask), expected, rtol=0, atol=1e-12)
    assert set(map(id, model.parameters_for_decay())) == set(map(id, model.g.parameters()))
    optimizer = make_optimizer(model, Recipe(0.01, 0.1, 1))
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert set(map(id, optimizer.param_groups[0]["params"])) == set(map(id, model.g.parameters()))


def test_masked_softmax_and_static() -> None:
    mask = torch.tensor([[True, True, False], [False, True, False]])
    scores = torch.tensor([[1.0, -1.0, 8.0], [4.0, 2.0, 9.0]], dtype=torch.float64)
    weights = masked_softmax_weights(scores, mask, 0.7)
    torch.testing.assert_close(
        weights.sum(-1), torch.ones(2, dtype=torch.float64), rtol=0, atol=1e-12
    )
    assert torch.count_nonzero(weights[~mask]) == 0
    with pytest.raises(ValueError):
        masked_softmax_weights(scores, torch.zeros_like(mask), 1.0)
    model = StaticLogits(3)
    torch.testing.assert_close(model.weights(mask), mask.double() / mask.sum(-1, keepdim=True))
    model.weights(mask)[0, 0].backward()
    assert model.logits.grad is not None and model.logits.grad[2] == 0


def test_forecaster_initial_and_m4_bounds() -> None:
    x = torch.randn(4, 3, 2, dtype=torch.float64)
    h = torch.rand(4, 3, dtype=torch.float64)
    assert torch.equal(ForecasterNet(2, [3, 3]).variance(h, x), h)
    model = Allocator(make_variant("M4", 2, [3], 0.0, 1.0, 0.75))
    assert isinstance(model.g, torch.nn.Linear)
    with torch.no_grad():
        model.g.weight.fill_(10.0)
    mask = torch.ones(4, 3, dtype=torch.bool)
    weights = model.weights(x, mask)
    assert torch.all(weights > 0) and torch.all(weights < 1)
    assert torch.all(weights.max(dim=1).values / weights.min(dim=1).values <= 7 + 1e-12)
