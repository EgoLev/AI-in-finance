"""Read-only D-067 checks of raw-prefix sleeves and decision-close risk-free quotes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aatc.config import load_protocol
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.strategies.sleeves import sleeve_targets
from aatc.study2.artifacts import publish_json
from aatc.study2.inputs import BASE_ASSETS, load_primary
from aatc.study2.seal import digest, freeze_proof


def known_quote_check(
    source: pd.Series, decisions: pd.DatetimeIndex, actual: np.ndarray
) -> dict[str, Any]:
    """Match each aligned close to the last nonmissing quote available by that decision close."""
    source = source.dropna()
    positions = source.index.searchsorted(decisions, side="right") - 1
    if (positions < 0).any():
        raise ValueError("no known quote at a decision")
    quote_dates = source.index[positions]
    known = source.iloc[positions].to_numpy()
    if actual.shape != known.shape:
        raise ValueError("aligned quotes do not match decision count")
    return dict(
        passed=bool((quote_dates <= decisions).all() and np.array_equal(known, actual)),
        decisions_checked=len(decisions),
        latest_quote_no_later_than_decision=bool((quote_dates <= decisions).all()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-input-timing-only", action="store_true", required=True)
    parser.parse_args()
    root, config = Path.cwd(), load_protocol()
    freeze_proof(root)
    folder = root / "results/study2/runs/A1a"
    blocked = json.loads((folder / "BLOCKED.json").read_text("utf-8"))
    if not blocked.get("reason", "").startswith("hard stop 4"):
        raise PermissionError("only the recorded D-067 suspicious-result diagnosis is authorized")
    frames = load_primary(root, pd.Timestamp(config.data.cutoff))
    market = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    decisions, failures = [], []
    for path in sorted((folder / "units").glob("*-mlp-0/arrays.npz")):
        record = json.loads(path.with_name("complete.json").read_text("utf-8"))
        if digest(path) != record["arrays_sha256"]:
            raise ValueError("published unit hash changed")
        with np.load(path, allow_pickle=False) as saved:
            for value, q in zip(saved["decision"], saved["sleeves"], strict=True):
                decision = pd.Timestamp(value, unit="ns")
                prefix = MarketData(
                    {t: frames[t].loc[:decision].copy() for t in (*BASE_ASSETS, "^IRX")}
                )
                rebuilt = sleeve_targets(prefix.view(until=decision), config)
                if (
                    rebuilt.dtype != q.dtype
                    or rebuilt.shape != q.shape
                    or rebuilt.tobytes() != q.tobytes()
                ):
                    failures.append(decision.isoformat())
                decisions.append(decision)
    dates = pd.DatetimeIndex(decisions)
    rates = align_irx(market, config).reindex(dates).to_numpy()
    rate_check = known_quote_check(frames["^IRX"]["Close"], dates, rates)
    publish_json(
        root / "results/cache/study2-d067-diagnosis/supplemental-timing.json",
        dict(
            label="D-067 raw-prefix sleeve and risk-free quote checks; no model fit or release",
            passed=not failures and rate_check["passed"],
            script_sha256=digest(Path(__file__)),
            sleeve_decisions_checked=len(dates),
            sleeve_failures=failures,
            IRX=rate_check,
        ),
    )


if __name__ == "__main__":
    main()
