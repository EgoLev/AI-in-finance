"""Independent active-set checks and near-vertex residual-gradient regressions."""

import itertools

import pytest
import torch

from aatc.config import load_protocol
from aatc.models.allocation import project_simplex, residual_allocation
from aatc.models.residual import MODEL_NAMES, ResidualPolicy
from aatc.training.loss import allocation_loss
from aatc.training.trainer import seed_everything

pytestmark = pytest.mark.unit
DTYPE = torch.float64
SATURATED_LOGITS = [5.632637755573944, -4.531285786285186, -4.268694760883159]


def test_transformer_position_init_scale():
    config = load_protocol()
    seed_everything(7)
    model = ResidualPolicy("transformer", torch.zeros(3, dtype=DTYPE), config)
    position = model.g.position.weight
    assert position.requires_grad and position.dtype == DTYPE
    assert config.models.transformer.pos_init_std == 0.02
    assert float(position.detach().std()) == pytest.approx(0.02, rel=0.1)
    assert abs(float(position.detach().mean())) < 0.002


def brute_projection(value):
    """Enumerate every nonempty simplex face, independently of the production sort."""
    candidates = []
    for count in range(1, len(value) + 1):
        for indices in itertools.combinations(range(len(value)), count):
            index = list(indices)
            point = torch.zeros_like(value)
            point[index] = value[index] - (value[index].sum() - 1) / count
            if (point >= 0).all():
                candidates.append(point)
    return min(candidates, key=lambda point: float((point - value).square().sum()))


def test_projection_values_identity_and_random_brute_force():
    values = torch.tensor([[2, 0, -1], [0.2, 0.3, 0.5], [-2, -2, -2]], dtype=DTYPE)
    expected = torch.tensor([[1, 0, 0], [0.2, 0.3, 0.5], [1 / 3] * 3], dtype=DTYPE)
    torch.testing.assert_close(project_simplex(values), expected, atol=1e-12, rtol=0)
    generator = torch.Generator().manual_seed(41)
    random = torch.randn((50, 3), generator=generator, dtype=DTYPE) * 3
    result = project_simplex(random)
    assert (result >= 0).all()
    torch.testing.assert_close(result.sum(-1), torch.ones(50, dtype=DTYPE), atol=1e-12, rtol=0)
    torch.testing.assert_close(project_simplex(result), result, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        result, torch.stack([brute_projection(row) for row in random]), atol=1e-12, rtol=0
    )
    feasible = random.softmax(-1)
    torch.testing.assert_close(project_simplex(feasible), feasible, atol=0, rtol=0)


def test_projection_gradcheck_away_from_boundaries():
    value = torch.tensor(
        [[0.4, 0.5, 0.6], [1.2, 0.8, -2], [0.2, 0.3, 0.5]], dtype=DTYPE, requires_grad=True
    )
    assert torch.autograd.gradcheck(project_simplex, (value,))


@pytest.mark.parametrize(
    "value", [torch.tensor(1.0), torch.empty(2, 0), torch.tensor([float("nan")])]
)
def test_projection_rejects_invalid_vectors(value):
    with pytest.raises(ValueError):
        project_simplex(value)


@pytest.mark.parametrize("logits", [SATURATED_LOGITS, [5.63, -4.53, -4.27]])
def test_near_vertex_allocation_sensitivity_and_shared_placebo_map(logits):
    config = load_protocol()
    anchor = torch.tensor(logits, dtype=DTYPE).softmax(-1)
    zero = torch.zeros(3, dtype=DTYPE, requires_grad=True)

    def mapping(logits):
        return residual_allocation(anchor, logits, config.models.residual.epsilon)

    torch.testing.assert_close(mapping(zero), anchor, atol=0, rtol=0)
    jacobian = torch.autograd.functional.jacobian(mapping, zero)
    assert torch.isfinite(jacobian).all() and torch.linalg.vector_norm(jacobian) >= 0.1
    u = torch.tensor([[3.0, -2.0, 1.0], [-1.0, 2.0, 0.0]], dtype=DTYPE)
    placebo = mapping(u)
    assert (placebo >= 0).all()
    torch.testing.assert_close(placebo.sum(-1), torch.ones(2, dtype=DTYPE), atol=1e-12, rtol=0)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saturated_anchor_exact_init_and_loss_gradient(name):
    config = load_protocol()
    seed_everything(7)
    b = torch.tensor(SATURATED_LOGITS, dtype=DTYPE)
    model = ResidualPolicy(name, b, config)
    x = torch.randn((4, 60, 35), dtype=DTYPE)
    allocation = model(x)
    torch.testing.assert_close(allocation, b.softmax(-1).expand(4, -1), atol=0, rtol=0)
    Q = torch.eye(4, dtype=DTYPE)[:3].expand(4, -1, -1)
    R = torch.tensor([[0.01, -0.02, 0.0, 0.0]] * 4, dtype=DTYPE)
    allocation_loss(allocation, Q, R, config, 0.5).backward()
    output = [module for module in model.g.modules() if isinstance(module, torch.nn.Linear)][-1]
    assert torch.isfinite(output.weight.grad).all() and output.weight.grad.norm() > 0
    assert torch.isfinite(output.bias.grad).all() and output.bias.grad.norm() > 0
