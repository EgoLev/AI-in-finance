"""Adaptive AI Trading Strategy Controller (AATC).

HSG "AI in Finance" group project. See AGENTS.md and docs/PROTOCOL.md.
"""

from typing import Final

ASSETS: Final[tuple[str, ...]] = ("SPY", "IEF", "GLD", "SHY")
SLEEVES: Final[tuple[str, ...]] = ("A", "B", "C")

__version__ = "0.1.0"

__all__ = ["ASSETS", "SLEEVES", "__version__"]
