"""D-067 withheld-result diagnostics only; never invokes a launcher or production finalizer."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

from aatc.config import IRX_DAYS_PER_YEAR, Protocol, load_protocol
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.evaluation.posthoc import hac_attribution
from aatc.execution import choose_workers
from aatc.features import daily as daily_module
from aatc.schedule import build_schedule
from aatc.strategies.sleeves import sleeve_tensor
from aatc.study2.artifacts import publish_json
from aatc.study2.inputs import BASE_ASSETS, Prepared, draft, load_primary, prepare
from aatc.study2.policy import fit_policy
from aatc.study2.production import arrays_for
from aatc.study2.runner import records
from aatc.study2.seal import digest, freeze_proof
from aatc.study2.walk import fold_masks, replay_stitched

LOGGER = logging.getLogger(__name__)
HAC_LAG = 8  # Existing written Study 1 exposure-attribution convention; D-071.
POISON_SEED = 12345  # Fixed diagnostic perturbation, never chosen by policy outcomes.


def implicated_policies(blocked: dict[str, Any]) -> list[str]:
    """Classify from the saved gate before allowing any performance-related diagnostic."""
    if not blocked.get("reason", "").startswith("hard stop 4"):
        raise PermissionError("non-hard-stop-4 gates do not authorize performance diagnostics")
    if blocked.get("passed") is not False or not blocked.get("suspicious"):
        raise ValueError("a genuine recorded suspicious-result block is required")
    return sorted({key.split("::")[0] for key in blocked["suspicious"]})


def bit_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Require exact dtype, shape and bytes, including signed zeros and NaN payloads."""
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )


def array_digest(array: np.ndarray) -> str:
    """Bind dtype/shape as well as primitive array bytes in diagnostic evidence."""
    header = json.dumps([array.dtype.str, list(array.shape)]).encode()
    return hashlib.sha256(header + b"\0" + array.tobytes()).hexdigest()


def state_digest(arrays: dict[str, np.ndarray]) -> str:
    """Hash every named state tensor without publishing trained weights."""
    value = {k: array_digest(v) for k, v in sorted(arrays.items())}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def poison_after(
    frames: dict[str, pd.DataFrame], end: pd.Timestamp
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Change all numeric quote values strictly after end, retaining dates and past bytes."""
    rng = np.random.default_rng(POISON_SEED)
    output, changed = {}, {}
    for name, source in frames.items():
        frame = source.copy(deep=True)
        mask = frame.index > end
        count = 0
        for column in frame.select_dtypes(include="number"):
            old = frame.loc[mask, column].to_numpy(copy=True)
            if np.issubdtype(old.dtype, np.integer):
                new = old + np.array(1, dtype=old.dtype)
            else:
                new = old * rng.uniform(0.65, 1.5, len(old)) + 1e-6
            frame.loc[mask, column] = new
            count += int(np.count_nonzero(old != new))
        output[name], changed[name] = frame, count
    return output, changed


def training_arrays(prepared: Prepared, year: int) -> dict[str, np.ndarray]:
    """Expose only the purged training tensors and fitted normalizer for byte checks."""
    train, _ = fold_masks(prepared.schedule, year)
    arrays = {k: t[train].numpy() for k, t in zip(("x", "q", "r"), prepared.batch, strict=True)}
    arrays.update(
        normalizer_mean=prepared.normalizer.mean.to_numpy(),
        normalizer_std=prepared.normalizer.std.to_numpy(),
    )
    for k in ("decision", "execution", "exit"):
        arrays["train_" + k] = prepared.schedule.loc[train, k].to_numpy(dtype="datetime64[ns]")
    return arrays


def compare_training(first: dict[str, np.ndarray], second: dict[str, np.ndarray]) -> dict[str, Any]:
    """Record each comparison separately; one failure cannot disappear in an aggregate flag."""
    if first.keys() != second.keys():
        raise ValueError("training array names differ")
    verdicts = {k: bit_equal(first[k], second[k]) for k in first}
    return dict(
        passed=all(verdicts.values()),
        verdicts=verdicts,
        clean_sha256={k: array_digest(v) for k, v in first.items()},
        poisoned_sha256={k: array_digest(v) for k, v in second.items()},
        shapes={k: list(v.shape) for k, v in first.items()},
    )


def require_decision_timing(
    calendar: pd.DatetimeIndex,
    decision: pd.Timestamp,
    execution: pd.Timestamp,
    exit_: pd.Timestamp,
    window: pd.DatetimeIndex,
    last_fitted_quote: pd.Timestamp,
    last_training_exit: pd.Timestamp,
) -> None:
    """Reject any window, fitted observation or label unavailable at the decision close."""
    if window.empty or window[-1] != decision or (window > decision).any():
        raise ValueError("feature window reaches beyond its decision close")
    if last_fitted_quote > decision or last_training_exit > decision:
        raise ValueError("fitted state uses information after decision close")
    position = calendar.searchsorted(decision, side="right")
    if (
        position >= len(calendar)
        or calendar[position] != execution
        or not decision < execution < exit_
    ):
        raise ValueError("execution is not next trading open or exit timing is invalid")


def check_timing(
    frames: dict[str, pd.DataFrame], prepared: Prepared, year: int, config: Protocol
) -> dict[str, Any]:
    """Check every OOS 35-feature window by recomputing on data truncated at its decision.

    Cache Q only after the original sleeve_tensor constructs every row via DataView(until=d).
    Prefix feature rebuilds reuse those causal targets, avoiding redundant quadratic sleeve work.
    This changes no feature arithmetic and tests shadow targets' strict-past selection as well.
    """
    market = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    schedule = build_schedule(market.calendar, config.schedule.primary_weekday)
    needed = max(config.sleeves.momentum_window, config.sleeves.vol_window)
    decisions = pd.DatetimeIndex(schedule["decision"])
    ready = decisions[market.calendar.searchsorted(decisions, side="right") > needed]
    causal_q = sleeve_tensor(market, ready, config)
    lookup = {d: causal_q[i] for i, d in enumerate(ready)}

    def cached_targets(
        prefix: MarketData, selected: pd.DatetimeIndex, _config: Protocol
    ) -> np.ndarray:
        if len(selected) and selected.max() > prefix.calendar[-1]:
            raise ValueError("cached sleeve target exceeds available prefix")
        return np.stack([lookup[d] for d in selected])

    train, test = fold_masks(prepared.schedule, year)
    end = pd.Timestamp(year=year - 1, month=12, day=31)
    last_quote = market.calendar[market.calendar <= end][-1]
    last_exit = prepared.schedule.loc[train, "exit"].max()
    selected = prepared.schedule.loc[test]
    expected_x, expected_q = (t[test].numpy() for t in prepared.batch[:2])
    if expected_x.shape[2] != 35:
        raise ValueError("A1a must have exactly the 35 inherited features")
    failures = []
    for i, row in enumerate(selected.itertuples(index=False)):
        decision = pd.Timestamp(row.decision)
        prefix_frames = {t: f.loc[:decision].copy() for t, f in frames.items()}
        prefix_market = MarketData({t: prefix_frames[t] for t in (*BASE_ASSETS, "^IRX")})
        with patch.object(daily_module, "sleeve_tensor", cached_targets):
            features = daily_module.daily_features(prefix_market, config)
        window = features.index[-config.features.lookback_days :]
        try:
            require_decision_timing(
                market.calendar, decision, row.execution, row.exit, window, last_quote, last_exit
            )
            x = prepared.normalizer.transform(features).iloc[-config.features.lookback_days :]
            if not bit_equal(x.to_numpy(), expected_x[i]):
                raise ValueError("prefix-truncated feature sequence is not bit-identical")
            if not bit_equal(lookup[decision], expected_q[i]):
                raise ValueError("DataView-only sleeve target differs from production input")
        except ValueError as error:
            failures.append(dict(decision=decision.isoformat(), error=str(error)))
    return dict(
        passed=not failures,
        year=year,
        decisions_checked=len(selected),
        feature_columns=35,
        feature_lookback=config.features.lookback_days,
        first_decision=selected["decision"].min().isoformat(),
        last_decision=selected["decision"].max().isoformat(),
        last_fitted_quote=last_quote.isoformat(),
        last_training_exit=last_exit.isoformat(),
        causal_sleeve_rows=len(ready),
        failures=failures,
    )


def fold_diagnostics(root_text: str, year: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One fixed diagnostic pass: poison future quotes and compare with saved production states."""
    root = Path(root_text)
    started = time.monotonic()
    config, spec = load_protocol(), draft(root)
    end = pd.Timestamp(year=year - 1, month=12, day=31)
    until = min(pd.Timestamp(spec["data"]["cutoff"]), pd.Timestamp(year=year + 1, month=1, day=10))
    # Poison the full primary snapshot, then apply exactly the production loader's date bound.
    all_frames = load_primary(root, pd.Timestamp(spec["data"]["cutoff"]))
    poisoned_all, changed = poison_after(all_frames, end)
    frames = {t: f.loc[:until].copy() for t, f in all_frames.items()}
    poisoned = {t: f.loc[:until].copy() for t, f in poisoned_all.items()}
    clean = prepare(frames, config, spec, "A1a", until=until, fit_end=end)
    future = prepare(poisoned, config, spec, "A1a", until=until, fit_end=end)
    comparison = compare_training(training_arrays(clean, year), training_arrays(future, year))
    train, test = fold_masks(future.schedule, year)
    batch = tuple(t[train] for t in future.batch)
    states, saved_inputs = [], []
    for record in rows:
        unit = record["unit"]
        saved = arrays_for(root, "A1a", record)
        for key, candidate in (
            ("sleeves", clean.batch[1][test].numpy()),
            ("returns", clean.batch[2][test].numpy()),
            ("normalizer_mean", clean.normalizer.mean.to_numpy()),
            ("normalizer_std", clean.normalizer.std.to_numpy()),
        ):
            saved_inputs.append(bit_equal(saved[key], candidate))
        for key in ("decision", "execution", "exit"):
            actual = clean.schedule.loc[test, key].to_numpy(dtype="datetime64[ns]").astype(np.int64)
            saved_inputs.append(bit_equal(saved[key], actual))
        if not comparison["passed"]:
            states.append(dict(unit=unit["id"], passed=False, not_fitted="training inputs changed"))
            continue
        # The same production cold trainer, exact saved unit settings, no tuning/checkpoints.
        model, _ = fit_policy(
            unit["model"],
            batch,
            config,
            epochs=unit["epochs"],
            seed=unit["seed"],
            lambda_=spec["calibration"]["fixed_lambda"],
            lr=unit["lr"],
            decay=unit["decay"],
        )
        actual_state = {"state::" + k: v.numpy() for k, v in model.state_dict().items()}
        expected_state = {k: v for k, v in saved.items() if k.startswith("state::")}
        same_names = actual_state.keys() == expected_state.keys()
        failed = [
            k
            for k in expected_state
            if k not in actual_state or not bit_equal(actual_state[k], expected_state[k])
        ]
        states.append(
            dict(
                unit=unit["id"],
                passed=same_names and not failed,
                state_arrays=len(expected_state),
                failed_arrays=failed,
                production_state_sha256=state_digest(expected_state),
                poisoned_state_sha256=state_digest(actual_state),
            )
        )
    timing = check_timing(frames, clean, year, config)
    return dict(
        year=year,
        training_end=end.isoformat(),
        until=until.isoformat(),
        future_numeric_values_changed=changed,
        training=comparison,
        states=states,
        saved_input_reconstruction_passed=all(saved_inputs),
        poisoning_passed=comparison["passed"]
        and all(r["passed"] for r in states)
        and all(saved_inputs),
        timing=timing,
        wall_seconds=time.monotonic() - started,
    )


def exposure_summary(allocations: np.ndarray, sleeves: np.ndarray) -> dict[str, Any]:
    """Mean decision targets, never drifted weights or a fitted alternative policy."""
    weights = np.einsum("tk,tki->ti", allocations, sleeves)
    mean = weights.mean(axis=0)
    spy = np.array([1.0, 0.0, 0.0, 0.0])
    balanced = np.array([0.6, 0.4, 0.0, 0.0])
    return dict(
        mean_sleeve_weights=allocations.mean(axis=0).tolist(),
        mean_asset_weights=mean.tolist(),
        asset_difference_vs_SPY=(mean - spy).tolist(),
        asset_difference_vs_60_40=(mean - balanced).tolist(),
    )


def attribution(root: Path, rows: list[dict[str, Any]], policies: list[str]) -> dict[str, Any]:
    """Requested diagnostic regression only; no Sharpe, CEQ, primary CIs or receipt publication."""
    config, spec = load_protocol(), draft(root)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["unit"]["model"] in ("mlp", "transformer"):
            key = f"{row['unit']['model']}-{row['unit']['seed']}"
            groups.setdefault(key, []).append(arrays_for(root, "A1a", row))
    for blocks in groups.values():
        blocks.sort(key=lambda b: b["execution"][0])
    template = groups["mlp-0"]
    for name in ("mlp", "transformer"):
        groups[name] = [
            {
                **block,
                "allocations": np.mean(
                    [groups[f"{name}-{s}"][i]["allocations"] for s in spec["execution"]["seeds"]],
                    axis=0,
                ),
            }
            for i, block in enumerate(template)
        ]
    anchor_blocks = [{**b, "allocations": np.full_like(b["allocations"], 1 / 3)} for b in template]
    anchor = replay_stitched(anchor_blocks, config)
    frames = load_primary(root, pd.Timestamp(spec["data"]["cutoff"]))
    market = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    decisions = np.concatenate([b["decision"] for b in template]).astype("datetime64[ns]")
    execution = anchor["execution"].astype("datetime64[ns]")
    exits = anchor["exit"].astype("datetime64[ns]")
    rates = align_irx(market, config).reindex(pd.DatetimeIndex(decisions)).to_numpy()
    days = (exits - execution) / np.timedelta64(1, "D")
    rf = (1 + rates / 100) ** (days / IRX_DAYS_PER_YEAR) - 1
    x = anchor["returns"][:, 0] - rf  # SPY is buy-and-hold: weekly turnover/cost is zero.
    results = {}
    for policy in policies:
        path = replay_stitched(groups[policy], config)
        result = hac_attribution(path["net"] - anchor["net"], x, HAC_LAG, 52)
        results[policy] = {**result, **exposure_summary(path["allocations"], path["sleeves"])}
    return dict(
        label="D-067 diagnostic attribution; primary results withheld; not a release",
        weeks=len(decisions),
        HAC="Newey-West/Bartlett",
        lag=HAC_LAG,
        annualization=52,
        sleeve_order=["A", "B", "C"],
        asset_order=list(BASE_ASSETS),
        anchor=exposure_summary(anchor["allocations"], anchor["sleeves"]),
        policies=results,
    )


def protected_inventory(root: Path) -> dict[str, str]:
    """Hash originals and sealed bytes opaquely; do not decode any confirmation observation."""
    paths = list((root / "results/study2/runs/A1a").rglob("*"))
    paths += list((root / "data/study2/sealed_k").rglob("*"))
    paths += [root / "docs/study2/freeze.json", root / "configs/study2/protocol.yaml"]
    return {p.relative_to(root).as_posix(): digest(p) for p in paths if p.is_file()}


def numerical_source_digest(raw: str) -> str:
    """Permit a worker handoff only when numerical functions and constants remain unchanged."""
    names = {
        "implicated_policies",
        "bit_equal",
        "array_digest",
        "state_digest",
        "poison_after",
        "training_arrays",
        "compare_training",
        "require_decision_timing",
        "check_timing",
        "fold_diagnostics",
        "exposure_summary",
        "attribution",
    }
    segments = {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            segments[node.name] = ast.get_source_segment(raw, node)
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"HAC_LAG", "POISON_SEED"}:
                    segments[target.id] = ast.unparse(node.value)
    if set(segments) != names | {"HAC_LAG", "POISON_SEED"}:
        raise ValueError("numerical diagnostic definitions are incomplete")
    return hashlib.sha256(json.dumps(segments, sort_keys=True).encode()).hexdigest()


def checkpoint_results(target: Path, years: list[int]) -> list[dict[str, Any]]:
    """Retain completed folds, even failures; never automatically repeat a completed check."""
    results = []
    for path in sorted(target.glob("fold-*.json")):
        result = json.loads(path.read_text("utf-8"))
        year = result["year"]
        if year not in years or path.name != f"fold-{year}.json":
            raise ValueError("unexpected diagnostic checkpoint")
        expected = {
            f"{year}-{model}-{seed}" for model in ("mlp", "transformer") for seed in range(5)
        }
        if {state["unit"] for state in result.get("states", [])} != expected:
            raise ValueError("incomplete diagnostic checkpoint; no automatic retry")
        results.append(result)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-withheld", action="store_true", required=True)
    parser.add_argument("--resume-diagnostics", action="store_true")
    args = parser.parse_args()
    if not args.diagnose_withheld:
        raise PermissionError("explicit diagnosis acknowledgement required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = Path.cwd()
    freeze_proof(root)
    folder = root / "results/study2/runs/A1a"
    blocked = json.loads((folder / "BLOCKED.json").read_text("utf-8"))
    policies = implicated_policies(blocked)
    target = root / "results/cache/study2-d067-diagnosis"
    if args.resume_diagnostics:
        handoff = json.loads((target / "handoff.json").read_text("utf-8"))
        old_source = target / "source-before-handoff.py"
        if digest(old_source) != handoff["original_source_sha256"]:
            raise ValueError("handoff source provenance differs")
        if numerical_source_digest(old_source.read_text("utf-8")) != numerical_source_digest(
            Path(__file__).read_text("utf-8")
        ):
            raise ValueError("worker handoff cannot change numerical checks")
        before = json.loads((target / "protected-before.json").read_text("utf-8"))
        if before != protected_inventory(root):
            raise ValueError("original evidence changed before diagnostic handoff")
    else:
        target.mkdir(parents=True, exist_ok=False)
        before = protected_inventory(root)
        publish_json(target / "protected-before.json", before)
    rows = records(folder)
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    if len(rows) != 294 or len(rows) != len(manifest["units"]):
        raise ValueError("complete 294-unit hash-verified production evidence required")
    if blocked["unit_hashes"] != {r["unit"]["id"]: r["arrays_sha256"] for r in rows}:
        raise ValueError("blocked gate does not bind these complete units")
    if {p.split("-")[0] for p in policies} != {"mlp", "transformer"}:
        raise ValueError("unexpected implicated models: diagnose conservatively before fitting")
    selected = [r for r in rows if r["unit"]["model"] in ("mlp", "transformer")]
    years = sorted({r["unit"]["year"] for r in selected})
    if years != list(range(2013, 2027)) or len(selected) != 140:
        raise ValueError("all 14 folds and ten model/seed states per fold required")
    results = checkpoint_results(target, years) if args.resume_diagnostics else []
    preserved = {r["year"] for r in results}
    remaining = [year for year in years if year not in preserved]
    peak = max(r["peak_rss_bytes"] for r in selected if r["unit"]["year"] in remaining)
    worker_plan = choose_workers(peak)
    publish_json(
        target / ("handoff-start.json" if args.resume_diagnostics else "start.json"),
        dict(
            start_utc=datetime.now(UTC).isoformat(),
            script_sha256=digest(Path(__file__)),
            blocked_sha256=digest(folder / "BLOCKED.json"),
            workers=worker_plan.__dict__,
            scope="140 poisoned diagnostic fits; never production execute/finalize or release",
            gate_inputs=blocked["suspicious"],
            completed_folds_preserved=sorted(preserved),
            remaining_folds=remaining,
            numerical_source_sha256=numerical_source_digest(Path(__file__).read_text("utf-8")),
        ),
    )
    started = time.monotonic()
    LOGGER.info(
        "D-067 diagnostics: %s preserved, %s remaining folds, %s workers",
        len(preserved),
        len(remaining),
        worker_plan.workers,
    )
    with ProcessPoolExecutor(max_workers=worker_plan.workers) as pool:
        jobs = {
            pool.submit(
                fold_diagnostics,
                str(root),
                year,
                [r for r in selected if r["unit"]["year"] == year],
            ): year
            for year in remaining
        }
        for future in as_completed(jobs):
            year = jobs[future]
            try:
                result = future.result()
            except Exception as error:
                result = dict(year=year, poisoning_passed=False, error=repr(error))
            publish_json(target / f"fold-{year}.json", result)
            results.append(result)
            LOGGER.info(
                "Fold %s: poison=%s timing=%s (%s/%s)",
                year,
                result["poisoning_passed"],
                result.get("timing", {}).get("passed"),
                len(results),
                len(years),
            )
    attributed = attribution(root, rows, policies)
    after = protected_inventory(root)
    unchanged = before == after
    report = dict(
        label="D-067 diagnostic checks; no release",
        gate_inputs=blocked["suspicious"],
        poisoning_passed=all(r["poisoning_passed"] for r in results),
        timing_passed=all(r.get("timing", {}).get("passed", False) for r in results),
        folds=sorted(results, key=lambda r: r["year"]),
        attribution=attributed,
        original_evidence_unchanged=unchanged,
        protected_inventory_sha256=digest(target / "protected-before.json"),
        wall_seconds=time.monotonic() - started,
        end_utc=datetime.now(UTC).isoformat(),
        completion_receipt_exists=(root / "results/study2/primary_complete.json").exists(),
    )
    publish_json(target / "diagnostics.json", report)
    LOGGER.info(
        "Diagnostics complete; original evidence unchanged=%s; no results released", unchanged
    )


if __name__ == "__main__":
    main()
