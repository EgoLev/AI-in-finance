"""Frozen human-run barriers, exact first-fold replay and complete A1a/K publication."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from aatc.config import (
    IRX_DAYS_PER_YEAR,
    SUSPICIOUS_DELTA_SHARPE,
    SUSPICIOUS_PLACEBO_PERCENTILE,
    load_protocol,
)
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.evaluation.inference import bootstrap_pair, placebo_null
from aatc.evaluation.metrics import paired_estimands
from aatc.study2.accounting import bind, engine
from aatc.study2.artifacts import publish_json, read_arrays, write_arrays
from aatc.study2.inputs import BASE_ASSETS, draft, load_primary
from aatc.study2.seal import digest, freeze_proof, gate_proof, load_confirmation
from aatc.study2.walk import replay_stitched, walk_units


def arrays_for(root: Path, step: str, record: dict[str, Any]) -> dict[str, Any]:
    """Read only an own-study complete unit with its recorded immutable hash."""
    path = root / "results/study2/runs" / step / "units" / record["unit"]["id"] / "arrays.npz"
    return read_arrays(root, path, record["arrays_sha256"])


def production_plan(root: Path, step: str) -> list[dict[str, Any]]:
    """Require frozen passed evidence; K additionally requires primary completion and unseal."""
    frozen = freeze_proof(root)
    spec, config = draft(root), load_protocol()
    controls = gate_proof(root, "controls-A1a-selected", frozen["gates"]["controls-A1a-selected"])
    if not controls["passed"]:
        raise RuntimeError("selected-setting controls must pass")
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    if step == "scratch-A1a":
        return walk_units(spec, "A1a", years[:1])
    if step == "A1a":
        if not (root / "results/study2/runs/scratch-A1a/DONE.json").exists():
            raise RuntimeError("complete independent A1a scratch required")
        runtime = json.loads((root / "results/study2/runtime-D066.json").read_text())
        if runtime["host"] != platform.node() or runtime["scratch_completion_sha256"] != digest(
            root / "results/study2/runs/scratch-A1a/DONE.json"
        ):
            raise RuntimeError("runtime projection requires this machine's independent scratch")
        if (
            runtime["mandatory_hours_at_10GiB"]
            > spec["runtime"]["mandatory_controller_hours_limit"]
        ):
            raise RuntimeError("mandatory runtime ceiling exceeded")
        return walk_units(spec, "A1a", years)
    if step == "K":
        # Validate access now; only this human command can reach the sealed reader.
        load_confirmation(root, "EWJ")
        refs = [
            {**u, "id": "reference-" + u["id"], "reference": True}
            for u in walk_units(spec, "K", years[:1])
        ]
        return refs + walk_units(spec, "K", years)
    raise ValueError("unknown production step")


def compare_arrays(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    """Exact array bytes, including state/normalizer/dates; ignore container metadata."""
    keys = set(actual) - {"__metadata__"}
    if keys != set(expected) - {"__metadata__"} or any(
        actual[k].dtype != expected[k].dtype
        or actual[k].shape != expected[k].shape
        or actual[k].tobytes() != expected[k].tobytes()
        for k in keys
    ):
        raise ValueError("first-fold byte comparison failed; no later fold may run")


def first_fold_barrier(root: Path, step: str, rows: list[dict[str, Any]]) -> None:
    """Independently compare all first-year seeds before any later-year unit is submitted."""
    from aatc.study2.runner import records

    year = load_protocol().walkforward.first_test_year
    actual = [r for r in rows if r["unit"]["year"] == year and not r["unit"].get("reference")]
    reference_rows = (
        records(root / "results/study2/runs/scratch-A1a")
        if step == "A1a"
        else [r for r in rows if r["unit"].get("reference")]
    )
    reference = {r["unit"]["id"].removeprefix("reference-"): r for r in reference_rows}
    expected = walk_units(draft(root), step, [year])
    if sorted(r["unit"]["id"] for r in actual) != sorted(u["id"] for u in expected):
        raise ValueError("first fold is incomplete")
    for row in actual:
        compare_arrays(
            arrays_for(root, step, row),
            arrays_for(
                root, "scratch-A1a" if step == "A1a" else step, reference[row["unit"]["id"]]
            ),
        )
    target = root / "results/study2/runs" / step / "FIRST_FOLD.json"
    if not target.exists():
        publish_json(target, dict(passed=True, compared_units=len(actual), year=year))


def suspicious_metrics(
    scores: dict[str, Any], null: Any
) -> tuple[dict[str, float], dict[str, float]]:
    """Apply hard stop 4 to every seed/ensemble, with strict threshold inequalities."""
    suspicious = {
        k: float(v[0] - scores["diagnostic_static-0"][0])
        for k, v in scores.items()
        if k not in ("anchor", "diagnostic_static-0")
        and v[0] - scores["diagnostic_static-0"][0] > SUSPICIOUS_DELTA_SHARPE
    }
    ranks = {
        name + "::" + metric: float(100 * np.mean(null[:, j] <= score[j]))
        for name, score in scores.items()
        if name not in ("anchor", "diagnostic_static-0")
        for j, metric in enumerate(("Sharpe", "CEQ"))
    }
    suspicious.update(
        {
            k + "-placebo-percentile": v
            for k, v in ranks.items()
            if v > SUSPICIOUS_PLACEBO_PERCENTILE
        }
    )
    return suspicious, ranks


def finish_walk(root: Path, step: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify every job, stitch all OOS targets, check suspicious results and publish once."""
    config, spec = load_protocol(), draft(root)
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    actual = [r for r in rows if not r["unit"].get("reference")]
    if sorted(r["unit"]["id"] for r in actual) != sorted(
        u["id"] for u in walk_units(spec, step, years)
    ):
        raise ValueError("full fold/model/seed coverage required")
    first_fold_barrier(root, step, rows)
    folder = root / "results/study2/runs" / step
    summary_path = folder / "summary.json"
    if summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved["unit_hashes"] != {r["unit"]["id"]: r["arrays_sha256"] for r in rows}:
            raise ValueError("completed summary inputs differ")
        if digest(folder / "stitched.npz") != saved["stitched_sha256"]:
            raise ValueError("stitched output hash differs")
        return cast(dict[str, Any], saved)
    models = spec["runtime"]["models"] if step == "A1a" else spec["confirmation"]["models"]
    blocks: dict[str, list[dict[str, Any]]] = {}
    for row in actual:
        key = f"{row['unit']['model']}-{row['unit']['seed']}"
        blocks.setdefault(key, []).append(arrays_for(root, step, row))
    for group in blocks.values():
        group.sort(key=lambda b: b["execution"][0])
    template = blocks["diagnostic_static-0"]
    for group in blocks.values():
        for shared, candidate in zip(template, group, strict=True):
            for field in (
                "decision",
                "execution",
                "exit",
                "sleeves",
                "returns",
                "normalizer_mean",
                "normalizer_std",
            ):
                if shared[field].tobytes() != candidate[field].tobytes():
                    raise ValueError("models/seeds must use identical fold inputs and dates")
    anchors = [{**b, "allocations": np.full_like(b["allocations"], 1 / 3)} for b in template]
    paths = {k: replay_stitched(v, config) for k, v in blocks.items()}
    paths["anchor"] = replay_stitched(anchors, config)
    for name in models:
        ensemble = [
            {
                **template[i],
                "allocations": np.mean(
                    [blocks[f"{name}-{s}"][i]["allocations"] for s in spec["execution"]["seeds"]],
                    axis=0,
                ),
            }
            for i in range(len(years))
        ]
        paths[name] = replay_stitched(ensemble, config)
    frames = load_primary(root, pd.Timestamp(spec["data"]["cutoff"]))
    market = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    decisions = np.concatenate([b["decision"] for b in template]).astype("datetime64[ns]")
    execution = paths["anchor"]["execution"].astype("datetime64[ns]")
    exits = paths["anchor"]["exit"].astype("datetime64[ns]")
    rates = align_irx(market, config).reindex(pd.DatetimeIndex(decisions)).to_numpy()
    days = (exits - execution) / np.timedelta64(1, "D")
    rf = (1 + rates / 100) ** (days / IRX_DAYS_PER_YEAR) - 1
    scores = {
        k: paired_estimands(
            p["net"], rf, config.evaluation.annualization, spec["calibration"]["fixed_lambda"]
        )
        for k, p in paths.items()
    }
    loss, simulator = engine(paths["anchor"]["returns"].shape[1], 3)
    null = bind(placebo_null, simulate=simulator, combine=loss.__globals__["combine"])(
        [np.full(3, 1 / 3) for _ in years],
        [b["sleeves"] for b in template],
        paths["anchor"]["returns"],
        rf,
        config,
    )
    suspicious, ranks = suspicious_metrics(scores, null)
    report = dict(
        passed=not suspicious,
        suspicious=suspicious,
        placebo_percentiles=ranks,
        scores={k: v.tolist() for k, v in scores.items()},
        unit_hashes={r["unit"]["id"]: r["arrays_sha256"] for r in rows},
    )
    if suspicious:
        return {**report, "reason": "hard stop 4; retain all outputs, do not continue or unseal"}
    ci, _ = bootstrap_pair(
        paths["transformer"]["net"],
        paths["anchor"]["net"],
        rf,
        config,
        config.evaluation.bootstrap.mean_block,
    )
    arrays = {
        "rf": rf,
        "decision": decisions,
        "execution": execution,
        "exit": exits,
        "placebo_estimands": null,
    }
    arrays.update(
        {
            k + "::" + field: v[field]
            for k, v in paths.items()
            for field in ("net", "allocations", "sleeves", "returns")
        }
    )
    target = folder / "stitched.npz"
    if target.exists():
        existing = read_arrays(root, target, digest(target))
        compare_arrays(existing, arrays)
    else:
        write_arrays(
            root, target, arrays, dict(variant=step, frozen_commit=freeze_proof(root)["commit"])
        )
    report.update(primary_CI=ci.tolist(), stitched_sha256=digest(target))
    publish_json(summary_path, report)
    return report


def primary_receipt(root: Path) -> None:
    """Issue completion only after A1a passed coverage, hashes, stitching and suspicious gates."""
    folder = root / "results/study2/runs/A1a"
    done = json.loads((folder / "DONE.json").read_text())
    if not done["passed"] or digest(folder / "stitched.npz") != done["stitched_sha256"]:
        raise ValueError("A1a completion evidence invalid")
    target = root / "results/study2/primary_complete.json"
    if not target.exists():
        publish_json(
            target,
            dict(
                status="complete",
                variants={"A1a": "complete"},
                freeze_commit=freeze_proof(root)["commit"],
                completed_at_utc=datetime.now(UTC).isoformat(),
                artifact="results/study2/runs/A1a/summary.json",
                artifact_sha256=digest(folder / "summary.json"),
            ),
        )
