"""Power map of the registered risk control for state-aware cash rules (c_low, c_high).

For every rule on a coarse grid: expected delta CEQ vs the 1/N anchor, per-dataset SD, and the
probability that 20 fresh datasets give mean > 2 SE (the registered A1b criterion), by Monte Carlo
(1000 groups x 20 datasets, weekly-shortcut generator, 96 test weeks). Also the 'noise floor':
how large the learned model's per-dataset SD (stored A1b deltas) is vs the best-case rule's SD.

Run:  .venv/Scripts/python.exe scripts/audit_claude/risk_power_grid.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import risk_audit as A  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def main() -> None:
    mc = A.fresh(20_000, 999_000)
    st, wk = A.test_slice(mc["state"]), A.test_slice(mc["weekly"])
    r = A.assets4(wk)
    grid = np.round(np.arange(0, 1.0001, 0.1), 2)
    res = {}
    for lam in (0.5, 1.0, 2.0, 5.0):
        best = None
        rows = []
        for cl in grid:
            for ch in grid:
                d = A.delta_ceq(A.rule_p(st, cl, ch), r, lam).reshape(1000, 20)
                m = d.mean(1)
                se = d.std(1, ddof=1) / np.sqrt(20)
                row = dict(c_low=float(cl), c_high=float(ch), expected=float(d.mean()),
                           sd=float(d.std()), p_pass=float((m > 2 * se).mean()))
                rows.append(row)
                if best is None or row["p_pass"] > best["p_pass"]:
                    best = row
        top_mean = max(rows, key=lambda x: x["expected"])
        res[str(lam)] = dict(max_power_rule=best, max_expected_rule=top_mean,
                             grid=rows)
        print(lam, "max-power", best, "max-mean", top_mean, flush=True)
    (OUT / "risk_power_grid.json").write_text(json.dumps(res, indent=1), "utf-8")


if __name__ == "__main__":
    main()
