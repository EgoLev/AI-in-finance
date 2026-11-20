"""Static policies and development-only risk matching, all evaluated in the shared simulator."""

import math

import torch

from aatc import ASSETS, SLEEVES
from aatc.config import CPU_THREADS, PASSIVE_EQUITY_WEIGHT, Protocol
from aatc.portfolio.simulator import simulate
from aatc.training.loss import allocation_loss


def equal_weight(periods: int) -> torch.Tensor:
    """Return identical sleeve targets for each supplied decision, without market observations."""
    return torch.full((periods, len(SLEEVES)), 1 / len(SLEEVES), dtype=torch.float64)


def passive_weights(periods: int, policy: str, spy_weight: float | None = None) -> torch.Tensor:
    """Return weekly asset targets; risk-matched spy_weight must be estimated on dev data only."""
    weights = torch.zeros((periods, len(ASSETS)), dtype=torch.float64)
    if policy == "spy":
        weights[:, ASSETS.index("SPY")] = 1
    elif policy == "60_40":
        weights[:, ASSETS.index("SPY")] = PASSIVE_EQUITY_WEIGHT
        weights[:, ASSETS.index("IEF")] = 1 - PASSIVE_EQUITY_WEIGHT
    elif policy == "risk_matched" and spy_weight is not None and 0 <= spy_weight <= 1:
        weights[:, ASSETS.index("SPY")] = spy_weight
        weights[:, ASSETS.index("SHY")] = 1 - spy_weight
    else:
        raise ValueError("unknown passive policy or invalid/missing dev-calibrated SPY weight")
    return weights


def fit_static(Q: torch.Tensor, R: torch.Tensor, config: Protocol, lambda_: float) -> torch.Tensor:
    """Fit constant logits on supplied chronological training periods, without validation tuning."""
    torch.set_num_threads(CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    logits = torch.zeros(len(SLEEVES), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=config.training.static_optimal.lr)
    for _ in range(config.training.static_optimal.steps):
        optimizer.zero_grad()
        loss = allocation_loss(logits.softmax(-1).expand(len(R), -1), Q, R, config, lambda_)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
    return logits.detach().clone()


def risk_matched_spy_weight(R: torch.Tensor, target_vol: float, config: Protocol) -> float:
    """Match weekly-rebalanced SPY/SHY net volatility to a dev-only target using the simulator."""
    kappa = config.costs.kappa_bps_primary / 10000

    def volatility(weight: float) -> float:
        result = simulate(passive_weights(len(R), "risk_matched", weight), R, kappa)
        return float(result.net_returns.std(correction=1)) * math.sqrt(
            config.evaluation.annualization
        )

    if not volatility(0) <= target_vol <= volatility(1):
        raise ValueError("dev static volatility is outside the passive risk-matching endpoints")
    lower, upper = 0.0, 1.0
    for _ in range(60):
        midpoint = (lower + upper) / 2
        if volatility(midpoint) < target_vol:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2
