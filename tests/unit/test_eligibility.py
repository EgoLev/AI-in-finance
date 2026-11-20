"""Control exclusions and mandatory baseline/sequence guards."""

import pytest
import torch

from aatc.config import load_protocol
from aatc.models.allocation import project_simplex, simplex_vertex_mask
from aatc.models.eligibility import assess_controls
from aatc.models.residual import MODEL_NAMES

pytestmark = pytest.mark.unit


def outcomes():
    return {name: {"overfit": True, "sequence": True} for name in MODEL_NAMES}


def test_optional_failure_excludes_without_reinstating_prior_exclusion():
    checks = outcomes()
    checks["lstm"]["noise"] = False
    result = assess_controls(checks, load_protocol())
    assert result.excluded == ("mlp_flat", "lstm") and not result.hard_stops
    assert "transformer" in result.included


@pytest.mark.parametrize("name", ["linear", "mlp"])
def test_required_baseline_failure_is_hard_stop(name):
    checks = outcomes()
    checks[name]["overfit"] = False
    assert assess_controls(checks, load_protocol()).hard_stops


def test_no_surviving_sequence_model_is_hard_stop():
    checks = outcomes()
    checks["lstm"]["sequence"] = False
    checks["transformer"]["sequence"] = False
    assert assess_controls(checks, load_protocol()).hard_stops


def test_exact_vertex_definition_and_dead_projection_jacobian():
    alloc = torch.tensor([[1.0, 0, 0], [0.5, 0.5, 0]], dtype=torch.float64)
    assert simplex_vertex_mask(alloc).tolist() == [True, False]
    point = torch.tensor([1.5, -0.2, -0.3], dtype=torch.float64, requires_grad=True)
    jacobian = torch.autograd.functional.jacobian(project_simplex, point)
    assert int(torch.linalg.matrix_rank(jacobian)) == 0
