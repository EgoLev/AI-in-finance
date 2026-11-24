"""Human K entry: inherited data checks after explicit unseal, then the frozen supervisor."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from aatc.config import Protocol
from aatc.data.verify import verify_market
from aatc.data.view import MarketData
from aatc.study2.inputs import BASE_ASSETS


def verify_frames(
    frames: dict[str, pd.DataFrame], equity: pd.DataFrame, config: Protocol
) -> dict[str, float]:
    """Inherit unchanged schema/actions/TR checks; substitute only the equity frame for validation.

    This is eligibility checking after unseal, not a policy or return calculation used for tuning.
    No threshold, universe, simulator or price adjustment is introduced.
    """
    if not equity.index.equals(frames["SPY"].index):
        raise ValueError("confirmation calendar differs; never select an intersection")
    aliased = {ticker: frames[ticker] for ticker in (*BASE_ASSETS, "^IRX")}
    aliased["SPY"] = equity
    return verify_market(MarketData(aliased), config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", choices=("EWU", "EWC"), required=True)
    parser.add_argument("--human-launch", action="store_true")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true")
    action.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    from study2_K_binding import supervisor

    return supervisor(
        Path.cwd(),
        args.ticker,
        human_launch=args.human_launch,
        status=args.status,
        stop=args.stop,
    )


if __name__ == "__main__":
    raise SystemExit(main())
