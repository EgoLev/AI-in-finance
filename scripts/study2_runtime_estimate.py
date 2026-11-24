"""Post-freeze timing/RAM projection from the independent A1a scratch; no return statistics."""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import psutil

from aatc.config import load_protocol
from aatc.study2.artifacts import publish_json
from aatc.study2.forecast_evaluation import cost_bound
from aatc.study2.inputs import draft
from aatc.study2.runner import records
from aatc.study2.seal import digest


def duration(cost: float, seeds: int, workers: int) -> float:
    """Measure the first shape serially; remaining same-shape seeds fill the largest safe pool."""
    return cost * (1 + math.ceil((seeds - 1) / workers))


def main() -> None:
    root = Path.cwd()
    spec, config = draft(root), load_protocol()
    folder = root / "results/study2/runs/scratch-A1a"
    if not (folder / "DONE.json").exists():
        raise RuntimeError("complete independent scratch required")
    local = root / "results/study2/runtime-D066.json"
    if local.exists():
        saved = json.loads(local.read_text("utf-8"))
        if saved["host"] != platform.node() or saved["scratch_completion_sha256"] != digest(
            folder / "DONE.json"
        ):
            raise RuntimeError("projection must match this machine's independent scratch")
        print(saved)
        return
    rows = records(folder)
    n0 = rows[0]["metrics"]["train_rows"]
    by_model = {}
    for row in rows:
        by_model.setdefault(row["unit"]["model"], []).append(row)
    scenarios = []
    for gib in [
        *spec["runtime"]["sensitivity_free_ram_gib"],
        psutil.virtual_memory().available / 2**30,
    ]:
        totals, counts = {}, []
        for variant in ("A1a", "K"):
            seconds = 0.0
            models = (
                spec["runtime"]["models"] if variant == "A1a" else spec["confirmation"]["models"]
            )
            for year in range(
                config.walkforward.first_test_year, config.walkforward.last_test_year + 1
            ):
                # 53 additional annual training weeks is a date-only conservative bound.
                ratio = (n0 + 53 * (year - config.walkforward.first_test_year)) / n0
                for model in ["diagnostic_static", *models]:
                    group = by_model[model]
                    cost = sum(r["seconds"] for r in group) / len(group)
                    peak = max(r["peak_rss_bytes"] for r in group) * ratio
                    capacity = min(11, math.floor((gib * 2**30 - 2**30) / (peak * 1.25)))
                    if capacity < 1:
                        seconds = math.inf
                        continue
                    counts.append(capacity)
                    seeds = 1 if model == "diagnostic_static" else len(spec["execution"]["seeds"])
                    overhead = spec["runtime"]["parameter_margin"]
                    cost *= ratio * overhead * (1.25 if variant == "K" else 1)
                    seconds += duration(cost, seeds, capacity) + 8 * (
                        1 + math.ceil((seeds - 1) / capacity)
                    )
            if variant == "K":
                # Independent first-fold reference is part of K's start/resume command.
                seconds += (
                    sum(r["seconds"] for m in ["diagnostic_static", *models] for r in by_model[m])
                    * 1.25
                )
            totals[variant] = seconds / 3600
        scenarios.append(
            dict(
                free_ram_GiB=gib,
                hours=totals,
                workers_range=[min(counts), max(counts)] if counts else None,
            )
        )
    ten = next(s for s in scenarios if s["free_ram_GiB"] == 10)
    result = dict(
        host=platform.node(),
        scratch_completion_sha256=digest(folder / "DONE.json"),
        scratch_units=len(rows),
        first_fold_training_rows=n0,
        measured_scratch_fit_seconds=sum(r["seconds"] for r in rows),
        measured_peak_bytes=max(r["peak_rss_bytes"] for r in rows),
        scenarios=scenarios,
        mandatory_hours_at_10GiB=sum(ten["hours"].values()),
        optional_forecast=cost_bound(root),
        method="new scratch per-model times/peaks; 53 added weeks/year; full peak scaled by rows; "
        "25% time margin; K 5/4 asset factor; first shape serial; live RAM rule; "
        "8s per pool; independent K first fold included; no performance statistics",
    )
    publish_json(local, result)
    review = root / "docs/study2/runtime-D066.json"
    if not review.exists():
        publish_json(review, result)
    print(result)


if __name__ == "__main__":
    main()
