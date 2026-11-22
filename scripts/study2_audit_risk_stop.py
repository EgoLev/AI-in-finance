"""Read-only replay of the failed risk gate from saved synthetic paths; no model fitting."""

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from aatc.config import load_protocol
from aatc.study2.accounting import engine
from aatc.study2.artifacts import publish_json, read_arrays
from aatc.study2.inputs import draft
from aatc.study2.runner import records


def main() -> None:
    root = Path.cwd()
    folder = root / "results/study2/runs/risk-linear"
    control = draft(root)["risk_control"]
    config = load_protocol()
    torch.set_num_threads(1)
    rows = records(folder)
    expected_seeds = list(range(control["first_seed"], control["first_seed"] + control["datasets"]))
    assert sorted(r["unit"]["seed"] for r in rows) == expected_seeds
    errors = []
    deltas = {variant: [] for variant in ("A1a", "A1b")}
    for row in rows:
        assert row["unit"]["model"] == "linear" and row["unit"]["family"] == "HAR-RV"
        path = folder / "units" / row["unit"]["id"] / "arrays.npz"
        arrays = read_arrays(root, path, row["arrays_sha256"])
        assert arrays["A1a::returns"].tobytes() == arrays["A1b::returns"].tobytes()
        for variant in deltas:
            a = torch.tensor(arrays[variant + "::allocations"])
            q = torch.tensor(arrays[variant + "::sleeves"])
            r = torch.tensor(arrays[variant + "::returns"])
            assert len(a) == control["periods"] - control["training_periods"]
            assert a.dtype == q.dtype == r.dtype == torch.float64
            loss, _ = engine(r.shape[1], q.shape[1])
            anchor = torch.full_like(a, 1 / q.shape[1])
            delta = float(
                loss(anchor, q, r, config, control["lambda"], training=False)
                - loss(a, q, r, config, control["lambda"], training=False)
            )
            delta *= config.evaluation.annualization
            errors.append(abs(delta - row["metrics"][variant]))
            deltas[variant].append(delta)
    blocked = json.loads((folder / "BLOCKED.json").read_text("utf-8"))
    assert max(errors) == 0
    for variant, values in deltas.items():
        assert float(np.mean(values)) == blocked[variant]["mean_delta_CEQ"]
        assert float(np.std(values, ddof=1) / np.sqrt(len(values))) == blocked[variant]["SE"]
    assert blocked["A1a"]["passed"] and not blocked["A1b"]["passed"]
    assert not blocked["passed"]
    report = dict(
        audited_at_utc=datetime.now(UTC).isoformat(),
        datasets=len(rows),
        saved_paths_per_variant=len(rows),
        OOS_weeks_per_path=96,
        maximum_absolute_replay_error=max(errors),
        all_hashes_verified=True,
        partial_outputs_used=False,
        model_fits_performed=0,
        original_shared_accounting_code_used=True,
        failed_gate=blocked,
    )
    target = root / "docs/study2/evidence/risk-linear-replay.json"
    publish_json(target, report)
    print(
        "20/20 complete units verified; "
        "all saved-path CEQ differences replay bit-exactly; zero fits."
    )


if __name__ == "__main__":
    main()
