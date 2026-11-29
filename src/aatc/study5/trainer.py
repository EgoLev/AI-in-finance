"""Deterministic full-batch training on supplied chronological batches."""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from aatc.portfolio.simulator import SimResult
from aatc.study5 import losses
from aatc.study5.models import Allocator, ForecasterNet, StaticLogits, VariantSpec

State = dict[str, Tensor]
Simulator = Callable[..., SimResult]


@dataclass(frozen=True)
class Recipe:
    """Hyperparameter tuple (lr, weight_decay, epochs, rho) for a training run."""

    lr: float
    weight_decay: float
    epochs: int
    rho: float = 0.0


def seed_everything(seed: int) -> None:
    """Seed stochastic training before constructing a model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def make_optimizer(
    model: Allocator | StaticLogits | ForecasterNet, recipe: Recipe
) -> torch.optim.AdamW:
    """Create AdamW groups with decay restricted to the designated parameters."""
    decay = model.parameters_for_decay()
    ids = {id(p) for p in decay}
    rest = [p for p in model.parameters() if id(p) not in ids and p.requires_grad]
    groups = [{"params": decay, "weight_decay": recipe.weight_decay}]
    if rest:
        groups.append({"params": rest, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=recipe.lr)


def _fit(
    model: Allocator | StaticLogits | ForecasterNet,
    recipe: Recipe,
    checkpoints: Sequence[int],
    objective: Callable[[], Tensor],
    grad_clip: float | None,
) -> dict[int, State]:
    if recipe.epochs < 0 or any(e < 0 or e > recipe.epochs for e in checkpoints):
        raise ValueError("checkpoints must lie within the training trajectory")
    if recipe.lr <= 0 or recipe.weight_decay < 0 or (grad_clip is not None and grad_clip <= 0):
        raise ValueError("invalid optimizer parameters")
    optimizer = make_optimizer(model, recipe)
    wanted = set(checkpoints)
    states: dict[int, State] = {}
    model.train()
    if 0 in wanted:
        states[0] = deepcopy(model.state_dict())
    for epoch in range(1, recipe.epochs + 1):
        optimizer.zero_grad()
        loss = objective()
        if not bool(torch.isfinite(loss)):
            raise ValueError("non-finite training objective")
        loss.backward()  # type: ignore[no-untyped-call]
        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if epoch in wanted:
            states[epoch] = deepcopy(model.state_dict())
    return states


def train_allocator(
    variant: VariantSpec | Allocator,
    x: Tensor,
    mask: Tensor,
    ret: Tensor,
    rf: Tensor,
    recipe: Recipe,
    seed: int,
    checkpoints: Sequence[int],
    *,
    kappa: float,
    lam: float,
    smooth_eps: float,
    simulator: Simulator,
    gamma: float,
    sharpe_eps: float,
    annualization: float,
    grad_clip: float,
    labels: Tensor | None = None,
) -> dict[int, State]:
    """Fit one trajectory on aligned decision inputs and subsequent holding returns."""
    if not math.isfinite(recipe.rho) or recipe.rho < 0:
        raise ValueError("rho must be finite and nonnegative")
    seed_everything(seed)
    spec = variant.spec if isinstance(variant, Allocator) else variant
    if recipe.rho > 0 and spec.name != "A1":
        raise ValueError("rho is supported only for A1")
    model = Allocator(spec)
    if spec.name == "M4" and labels is None:
        raise ValueError("M4 requires direction labels")

    def objective() -> Tensor:
        if spec.name == "M4":
            assert labels is not None
            return losses.bce_logits_loss(model.scores(x), labels, mask)
        weights = model.weights(x, mask)
        result = simulator(weights, ret, kappa, smooth_eps)
        if spec.name == "M1":
            return losses.turnover_penalised_loss(result, lam, gamma)
        if spec.name == "M2":
            return losses.negative_sharpe_loss(result.net_returns, rf, sharpe_eps, annualization)
        loss = losses.mean_variance_loss(result.net_returns, lam)
        if recipe.rho > 0:
            loss = loss + recipe.rho * losses.shrinkage_penalty(weights, mask)
        return loss

    return _fit(model, recipe, checkpoints, objective, grad_clip)


def predict_weights(
    variant: VariantSpec | Allocator, state: State, x: Tensor, mask: Tensor
) -> Tensor:
    """Predict each decision week's weights with dropout disabled."""
    model = Allocator(variant.spec if isinstance(variant, Allocator) else variant)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return model.weights(x, mask).detach().clone()


def validation_objective(
    weights: Tensor,
    ret: Tensor,
    kappa: float,
    lam: float,
    annualization: float,
    simulator: Simulator,
) -> float:
    """Evaluate exact costs on a new path beginning at its first supplied week."""
    with torch.no_grad():
        return float(
            -losses.ceq(simulator(weights, ret, kappa, None).net_returns, lam, annualization)
        )


def train_static(
    mask: Tensor,
    ret: Tensor,
    recipe: Recipe,
    kappa: float,
    lam: float,
    smooth_eps: float,
    simulator: Simulator,
    checkpoints: Sequence[int],
    *,
    grad_clip: float | None = None,
) -> dict[int, State]:
    """Fit constant logits using the supplied chronological holding returns."""
    seed_everything(0)
    model = StaticLogits(mask.shape[1])

    def objective() -> Tensor:
        return losses.mean_variance_loss(
            simulator(model.weights(mask), ret, kappa, smooth_eps).net_returns, lam
        )

    return _fit(model, recipe, checkpoints, objective, grad_clip)


def train_forecaster(
    f_variant: ForecasterNet,
    z: Tensor,
    mask: Tensor,
    rv: Tensor,
    h_har: Tensor,
    recipe: Recipe,
    seed: int,
    checkpoints: Sequence[int],
    floor: float,
    grad_clip: float,
) -> dict[int, State]:
    """Fit forecasts against aligned subsequent realized variances."""
    seed_everything(seed)
    linears = [layer for layer in f_variant.g.net if isinstance(layer, nn.Linear)]
    model = ForecasterNet(linears[0].in_features, [layer.out_features for layer in linears[:-1]])

    def objective() -> Tensor:
        return losses.qlike_loss(rv, model.variance(h_har, z), floor, mask)

    return _fit(model, recipe, checkpoints, objective, grad_clip)


def predict_forecast(state: State, z: Tensor, h_har: Tensor) -> Tensor:
    """Predict aligned variances from decision-time inputs and HAR forecasts."""
    weights = [(key, value) for key, value in state.items() if key.endswith("weight")]
    if not weights:
        raise ValueError("invalid forecaster state")
    hidden = [value.shape[0] for _, value in weights[:-1]]
    model = ForecasterNet(weights[0][1].shape[1], hidden)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return model.variance(h_har, z).detach().clone()


def ensemble_weights(values: Sequence[Tensor]) -> Tensor:
    """Average aligned weekly portfolio weights across seeds."""
    return torch.stack(list(values)).mean(dim=0)


def ensemble_log_variance(values: Sequence[Tensor]) -> Tensor:
    """Average aligned forecast log variances across seeds."""
    return torch.stack(list(values)).log().mean(dim=0).exp()


def select_recipe(table: Mapping[tuple[float, float, int], float]) -> tuple[Recipe, bool]:
    """Select the minimum-loss (lr, weight_decay, epochs) recipe with deterministic tie-breaks."""
    if not table or any(not math.isfinite(value) for value in table.values()):
        raise ValueError("selection table must be nonempty and finite")
    lr, decay, epochs = min(table, key=lambda k: (table[k], k[2], k[0], k[1]))
    return Recipe(lr, decay, epochs), epochs == max(k[2] for k in table)


def select_recipe_rho(
    table: Mapping[tuple[float, float, float, int], float],
) -> tuple[Recipe, bool]:
    """Select by validation value, then epochs, rho, learning rate and decay."""
    if not table or any(not math.isfinite(value) for value in table.values()):
        raise ValueError("selection table must be nonempty and finite")
    rho, lr, decay, epochs = min(table, key=lambda k: (table[k], k[3], k[0], k[1], k[2]))
    return Recipe(lr, decay, epochs, rho), epochs == max(k[3] for k in table)
