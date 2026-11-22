"""Reuse the original simulator's code objects with private dimension bindings; no new engine."""

from __future__ import annotations

from collections.abc import Callable
from types import FunctionType
from typing import Any, cast

from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import allocation_loss


def bind(function: Callable[..., Any], **overrides: Any) -> Callable[..., Any]:
    """Preserve an original pure function's exact bytecode/defaults, changing private globals only.

    No original module/global is mutated. All research operations execute the single original
    implementation; only ASSETS/SLEEVES and calls to identically bound functions differ.
    """
    function_copy = FunctionType(
        function.__code__,
        {**function.__globals__, **overrides},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    function_copy.__kwdefaults__ = (
        function.__kwdefaults__.copy() if function.__kwdefaults__ is not None else None
    )
    return cast(Callable[..., Any], function_copy)


def engine(assets: int, sleeves: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Bind original accounting to the supplied asset/sleeve dimensions at each decision."""
    if assets < 1 or sleeves < 1:
        raise ValueError("positive accounting dimensions required")
    scope = dict(ASSETS=tuple(range(assets)), SLEEVES=tuple(range(sleeves)))
    combination = bind(combine, **scope)
    simulator = bind(simulate, **scope)
    loss = bind(allocation_loss, combine=combination, simulate=simulator)
    return loss, simulator
