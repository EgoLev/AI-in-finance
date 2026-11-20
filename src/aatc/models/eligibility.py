"""Predeclared control eligibility; failed optional models are never promoted by performance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from aatc.config import ModelName, Protocol
from aatc.models.residual import MODEL_NAMES


@dataclass(frozen=True)
class Eligibility:
    included: tuple[ModelName, ...]
    excluded: tuple[ModelName, ...]
    hard_stops: tuple[str, ...]


def assess_controls(
    outcomes: Mapping[ModelName, Mapping[str, bool]], config: Protocol
) -> Eligibility:
    """Exclude any failed model; require the last-day baselines and a surviving sequence model.

    Input is the complete predeclared synthetic-control record, never research OOS returns.
    Prior exclusions are irreversible within this study; no repeated run can reinstate a model.
    """
    excluded = tuple(
        name
        for name in MODEL_NAMES
        if name in config.models.excluded
        or not outcomes.get(name)
        or not all(outcomes[name].values())
    )
    included = tuple(name for name in MODEL_NAMES if name not in excluded)
    stops = [
        f"required last-day model failed: {name}"
        for name in ("linear", "mlp")
        if name not in included
    ]
    if not any(
        name in included and outcomes[name].get("sequence", False)
        for name in ("transformer", "lstm")
    ):
        stops.append("no sequence model passed all controls including sequence positive")
    return Eligibility(included, excluded, tuple(stops))
