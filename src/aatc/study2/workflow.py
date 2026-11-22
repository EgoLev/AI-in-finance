"""Registered Study2 long-step plans and unit handlers; no agent launch of real walk-forwards."""

from __future__ import annotations

import json
import math
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc.config import load_protocol
from aatc.features.normalizer import Normalizer
from aatc.study2.accounting import engine
from aatc.study2.calibration import calibration_units, fit_trajectory, select_grid
from aatc.study2.forecaster import ForecastSpec, Pool, Volatility, ewma, fit_volatility, qlike
from aatc.study2.inputs import draft, load_pool
from aatc.study2.policy import Batch, fit_policy
from aatc.study2.risk_control import fit_case

Array = npt.NDArray[np.float64]


def forecast_spec(spec: dict[str, Any]) -> ForecastSpec:
    r = spec["risk"]
    return ForecastSpec(
        lookback=r["lstm"]["lookback"],
        hidden=r["lstm"]["hidden"],
        horizon=r["horizon_sessions"],
        stride=r["stride"],
        floor=r["variance_floor"],
        windows=tuple(r["har_windows"][-2:]),
        batch_size=r["batch_size"],
        lr=r["learning_rate"],
        decay=r["weight_decay"],
        clip=r["gradient_clip"],
        seed=r["lstm"]["seed"],
    )


def completed(root: Path, step: str) -> dict[str, Any]:
    path = root / "results/study2/runs" / step / "DONE.json"
    if not path.exists():
        raise RuntimeError(f"prerequisite {step} is incomplete; do not bypass")
    return cast(dict[str, Any], json.loads(path.read_text("utf-8")))


def plan(root: Path, step: str, *, synthetic: bool = False) -> list[dict[str, Any]]:
    """Plan only written units; real walks require freeze and an explicit human launch receipt."""
    if synthetic:
        return [dict(id=f"unit-{i}", kind="synthetic", index=i, step_type=step) for i in range(3)]
    spec = draft(root)
    if step == "A1a-calibration":
        if not completed(root, "controls-A1a-D066").get("passed"):
            raise RuntimeError("corrected A1a controls must pass first")
        return calibration_units(spec)
    if step in ("scratch-A1a", "A1a", "K"):
        from aatc.study2.production import production_plan

        return production_plan(root, step)
    hardware = json.loads((root / "docs/study2/hardware.json").read_text("utf-8"))
    if step == "forecaster-evaluation":
        from aatc.study2.forecast_evaluation import cost_bound
        from aatc.study2.seal import freeze_proof

        freeze_proof(root)
        if not cost_bound(root)["eligible"]:
            return []
        first, last = spec["forecast_evaluation"]["years"]
        return [
            dict(id=str(year), kind="forecast-evaluation", year=year, device=hardware["device"])
            for year in range(first, last + 1)
        ]
    if step == "forecaster-calibration":
        return [dict(id="dev-through-2010", kind=step, device=hardware["device"])]
    if step == "forecaster-control":
        calibration = completed(root, "forecaster-calibration")
        c = spec["forecaster_control"]
        return [
            dict(
                id=f"GARCH-{seed}",
                kind=step,
                seed=seed,
                device=hardware["device"],
                epochs=calibration["selected_epochs"],
            )
            for seed in range(c["seeds"][0], c["seeds"][1] + 1)
        ]
    if step in ("controls-A1a", "controls-A1b", "controls-A1a-D066", "controls-A1a-selected"):
        variant = step.split("-")[1]
        # Initial inherited controls use written pre-calibration lr/decay, never saved fits.
        config = load_protocol(root / "configs/protocol.yaml")
        units = [
            dict(
                id="overfit-" + model,
                kind="policy-control",
                variant=variant,
                model=model,
                control="overfit",
                seed=7,
                epochs=max(config.training.epoch_grid),
            )
            for model in spec["runtime"]["models"]
        ]
        units += [
            dict(
                id="last-" + model,
                kind="policy-control",
                variant=variant,
                model=model,
                control="last",
                seed=19,
                epochs=max(config.training.epoch_grid),
            )
            for model in ("linear", "mlp")
        ]
        units += [
            dict(
                id="sequence-" + model,
                kind="policy-control",
                variant=variant,
                model=model,
                control="sequence",
                seed=19,
                epochs=max(config.training.epoch_grid),
            )
            for model in ("mlp", "transformer")
        ]
        units += [
            dict(
                id=f"noise-linear-{seed}",
                kind="policy-control",
                variant=variant,
                model="linear",
                control="noise",
                seed=seed,
                epochs=max(config.training.epoch_grid),
            )
            for seed in range(20)
        ]
        if step in ("controls-A1a-D066", "controls-A1a-selected"):
            for unit in units:
                unit["normalize"] = True
                if step == "controls-A1a-selected":
                    selected = completed(root, "A1a-calibration")["selected"][unit["model"]]
                    unit.update({k: selected[k] for k in ("lr", "decay", "epochs")})
        return units
    if step in ("risk-linear", "risk-mlp", "risk-transformer"):
        completed(root, "controls-A1a")
        completed(root, "controls-A1b")
        choice = completed(root, "forecaster-control")
        c = spec["risk_control"]
        name = step.split("-", 1)[1]
        return [
            dict(
                id=f"dataset-{seed}",
                kind="risk-control",
                model=name,
                seed=seed,
                family=choice["forecaster"],
                epochs=max(load_protocol().training.epoch_grid),
            )
            for seed in range(c["first_seed"], c["first_seed"] + c["datasets"])
        ]
    raise RuntimeError(
        f"{step}: implementation/prerequisite gate incomplete; no research run authorized"
    )


def validation_loss(
    model: Volatility, pool: Pool, train_end: pd.Timestamp, assets: list[str], device: str
) -> float:
    """Score only dev-validation ETF targets; use the original train-only normalizer."""
    by_asset: dict[str, list[float]] = {asset: [] for asset in assets}
    selected = [
        i
        for i, (group, t, _) in enumerate(pool.offsets)
        if pool.names[group] in assets and pool.dates[group][t] > train_end
    ]
    for start in range(0, len(selected), pool.spec.batch_size):
        ids = selected[start : start + pool.spec.batch_size]
        x = torch.stack([pool[i][0] for i in ids]).to(device)
        with torch.no_grad():
            forecasts = model(x).exp().cpu().numpy().astype(np.float64)
        realized = np.exp([pool.offsets[i][2] for i in ids])
        losses = qlike(realized, forecasts, pool.spec.floor)
        for i, value in zip(ids, losses, strict=True):
            by_asset[pool.names[pool.offsets[i][0]]].append(float(value))
    if any(not values for values in by_asset.values()):
        raise ValueError("every ETF requires complete dev-validation forecasts")
    return float(np.mean([np.mean(values) for values in by_asset.values()]))


def calibrate_forecaster(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit <=2010 only, select checkpoint on <=2012 only; no real test data is loaded."""
    spec = draft(root)
    fspec = forecast_spec(spec)
    end = pd.Timestamp(spec["calibration"]["dev_train_end"])
    dev_end = pd.Timestamp(spec["calibration"]["dev_end"])
    pool = Pool(load_pool(root, end), end, fspec)
    started = time.monotonic()
    model, checkpoints = fit_volatility(
        pool,
        epochs=max(spec["risk"]["forecaster_epoch_grid"]),
        device=unit["device"],
        checkpoints=tuple(spec["risk"]["forecaster_epoch_grid"]),
    )
    fit_seconds = time.monotonic() - started
    validation = Pool(
        load_pool(root, dev_end),
        dev_end,
        replace(fspec, stride=1),
        normalizer=(pool.mean, pool.std),
    )
    arrays: dict[str, Any] = dict(mean=pool.mean, std=pool.std)
    metrics = []
    for epoch, state in checkpoints.items():
        model.load_state_dict(state)
        score = validation_loss(
            model, validation, end, spec["data"]["primary_risky_assets"], unit["device"]
        )
        metrics.append(dict(epochs=epoch, QLIKE=score))
        arrays.update({f"epoch{epoch}::{key}": value.numpy() for key, value in state.items()})
    selected = min(metrics, key=lambda row: (row["QLIKE"], row["epochs"]))
    # Date/window counts only: cost gate never chooses the checkpoint.
    counts = []
    # Count all annual windows structurally from permitted training dates; no held-out outcome
    # summaries. Future fold sizes are extrapolated from the dev count and date-only year span.
    years = list(
        range(*[spec["runtime"]["forecast_years"][0], spec["runtime"]["forecast_years"][1] + 1])
    )
    for year in years:
        counts.append(len(pool) * (year - 1926) / (end.year + 1 - 1926))
    projected = fit_seconds * sum(counts) / len(pool) * selected["epochs"] / max(checkpoints)
    projected += fit_seconds  # Include this dev trajectory, not just production fits.
    c = spec["forecaster_control"]
    control_windows = max(0, (c["training_days"] - 85) // fspec.stride)
    projected += (
        fit_seconds
        * c["datasets"]
        * control_windows
        / len(pool)
        * selected["epochs"]
        / max(checkpoints)
    )
    hardware = json.loads((root / "docs/study2/hardware.json").read_text("utf-8"))
    return arrays, dict(
        selected_epochs=selected["epochs"],
        checkpoints=metrics,
        train_windows=len(pool),
        train_end=str(end.date()),
        dev_end=str(dev_end.date()),
        fit_seconds=fit_seconds,
        projected_total_forecaster_hours=projected / 3600,
        runtime_stop=projected > spec["risk"]["total_cost_limit_hours"] * 3600,
        runtime_method="dev time/window, annual date spans; includes dev/control/annual fits",
        hardware=hardware,
        torch_version=torch.__version__,
        host=platform.node(),
        dtype="float32",
    )


def garch_series(spec: dict[str, Any], seed: int) -> pd.Series[float]:
    """Zero conditional mean; next innovation independent of causal nonlinear GJR variance."""
    c = spec["forecaster_control"]
    total = c["burn_in_days"] + c["training_days"] + c["test_days"]
    random = np.random.default_rng(seed)
    variance = c["omega"] / (1 - c["alpha"] - c["beta"] - c["nonlinear_gamma"] / 2)
    values = np.empty(total)
    for t in range(total):
        values[t] = np.sqrt(variance) * random.normal()
        variance = (
            c["omega"]
            + c["alpha"] * values[t] ** 2
            + c["beta"] * variance
            + c["nonlinear_gamma"] * (values[t] < 0) * values[t] ** 2
        )
    values = values[c["burn_in_days"] :]
    return pd.Series(values, index=pd.bdate_range("1900-01-01", periods=len(values)))


def forecaster_control(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the registered single-series nonlinear control once; no repairs/retries."""
    spec, fspec = draft(root), forecast_spec(draft(root))
    returns = garch_series(spec, unit["seed"])
    train_end = returns.index[spec["forecaster_control"]["training_days"] - 1]
    pool = Pool({"synthetic": returns}, train_end, fspec)
    model, _ = fit_volatility(pool, epochs=unit["epochs"], device=unit["device"])
    validation = Pool(
        {"synthetic": returns},
        returns.index[-1],
        ForecastSpec(**{**asdict(fspec), "stride": 1}),
        normalizer=(pool.mean, pool.std),
    )
    variance = ewma(cast(Array, returns.to_numpy(dtype=np.float64)), spec["risk"]["ewma_lambda"])
    improvements = []
    indices = [i for i, (_, t, _) in enumerate(validation.offsets) if returns.index[t] > train_end]
    for start in range(0, len(indices), fspec.batch_size):
        selected = indices[start : start + fspec.batch_size]
        x = torch.stack([validation[i][0] for i in selected]).to(unit["device"])
        with torch.no_grad():
            prediction = model(x).exp().cpu().numpy().astype(np.float64)
        target = np.exp([validation.offsets[i][2] for i in selected])
        benchmark = np.array([fspec.horizon * variance[validation.offsets[i][1]] for i in selected])
        improvements.extend(
            (
                qlike(target, benchmark, fspec.floor) - qlike(target, prediction, fspec.floor)
            ).tolist()
        )
    return {}, dict(
        QLIKE_improvement=float(np.mean(improvements)),
        device=unit["device"],
        dtype="float32",
        torch_version=torch.__version__,
    )


def control_data(variant: str, seed: int, signal: str, periods: int = 256) -> Batch:
    """Inherited planted/noise generator streams unchanged; extra risk columns use separate RNG."""
    random = np.random.default_rng(seed)
    x = random.normal(0.0, 0.1, (periods, 60, 35))
    observable = random.choice([-1.0, 1.0], periods)
    if signal == "sequence":
        x[:, -1] = 0
        x[:, -11, 0] = observable
    else:
        x[:, -1, 0] = observable
    r = random.normal(0.0, 0.01, (periods, 4))
    if signal != "noise":
        r[:, 0] += 0.025 * observable
        r[:, 1] -= 0.025 * observable
    r += 0.001
    sleeves = 3 if variant == "A1a" else 4
    q = np.broadcast_to(np.eye(4)[:sleeves], (periods, sleeves, 4)).copy()
    if variant != "A1a":
        added = np.random.default_rng(np.random.SeedSequence([seed, 3])).normal(
            0.0, 0.1, (periods, 60, 4)
        )
        if signal == "sequence":
            added[:, -1] = 0
        x = np.concatenate([x, added], -1)
    return torch.tensor(x), torch.tensor(q), torch.tensor(r)


def normalized_control(batch: Batch, split: int, clip: float) -> tuple[Batch, Normalizer]:
    """Fit the production normalizer on training sequence rows only; freeze it for test rows.

    Synthetic windows have independently generated rows, rather than overlapping daily quotes.
    Each generated training row therefore enters once; no held-out row estimates statistics.
    """
    x, q, r = batch
    dates = pd.bdate_range("1900-01-01", periods=x.shape[0] * x.shape[1])
    frame = pd.DataFrame(x.numpy().reshape(-1, x.shape[-1]), index=dates)
    norm = Normalizer.fit(frame, dates[split * x.shape[1] - 1], clip)
    values = norm.transform(frame).to_numpy().reshape(x.shape)
    return (torch.tensor(values), q, r), norm


def policy_control(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """One fixed control fit; uniform anchor replaces the old anchor, with thresholds unchanged."""
    config = load_protocol(root / "configs/protocol.yaml")
    signal = unit["control"]
    batch = control_data(
        unit["variant"], unit["seed"], signal, periods=30 if signal == "overfit" else 256
    )
    split = 30 if signal == "overfit" else 160
    if unit.get("normalize"):
        batch, _ = normalized_control(batch, split, config.features.zscore_clip)
    train = tuple(t[:split] for t in batch)
    model, _ = fit_policy(
        unit["model"],
        cast(Batch, train),
        config,
        epochs=unit["epochs"],
        seed=0,
        lambda_=0.5,
        lr=unit.get("lr", config.training.lr),
        decay=unit.get("decay", config.training.weight_decay),
    )
    loss, simulator = engine(4, batch[1].shape[1])
    x, q, r = batch if signal == "overfit" else tuple(t[split:] for t in batch)
    with torch.no_grad():
        allocation = model(x)
        anchor = torch.full_like(allocation, 1 / q.shape[1])
        learned = simulator(
            (allocation.unsqueeze(-1) * q).sum(1), r, config.costs.kappa_bps_primary / 10000
        ).net_returns
        baseline = simulator(
            (anchor.unsqueeze(-1) * q).sum(1), r, config.costs.kappa_bps_primary / 10000
        ).net_returns
        delta = float(
            learned.mean() / learned.std(correction=1)
            - baseline.mean() / baseline.std(correction=1)
        ) * math.sqrt(52)
        gain = float(
            loss(anchor, q, r, config, 0.5, training=False)
            - loss(allocation, q, r, config, 0.5, training=False)
        )
    result: dict[str, Any] = dict(
        delta_sharpe=delta,
        loss_improvement=gain,
        model_seed=0,
        data_seed=unit["seed"],
        epochs=unit["epochs"],
        lr=unit.get("lr", config.training.lr),
        weight_decay=unit.get("decay", config.training.weight_decay),
        lambda_=0.5,
        device="cpu",
        dtype="float64",
        torch_threads=1,
    )
    if signal == "overfit":
        result["passed"] = gain > 0.001
    elif signal == "last":
        result["passed"] = delta > 0.5
    return {"allocations": allocation.numpy()}, result


def perform(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Dispatch a declared unit; no unknown unit or hidden real-training fallback is allowed."""
    if unit["kind"] == "synthetic":
        # Test synchronization marker is outside published unit output; interrupted work is redone.
        folder = root / "results/study2/runs" / unit["step_type"]
        (folder / "started.txt").write_text(str(unit["index"]), encoding="utf-8")
        if (folder / "hold").exists():
            while (folder / "hold").exists():
                time.sleep(0.05)
        model: torch.nn.Module
        if unit["step_type"].startswith("forecaster"):
            dates = pd.bdate_range("1900-01-01", periods=110)
            series = {"synthetic": pd.Series(np.sin(np.arange(110)) / 100, index=dates)}
            pool = Pool(series, dates[-1], ForecastSpec())
            model, _ = fit_volatility(pool, epochs=1, device="cpu")
        else:
            config = load_protocol()
            batch = control_data("A1a", unit["index"], "last", periods=6)
            model, _ = fit_policy(
                "linear",
                batch,
                config,
                epochs=2,
                seed=unit["index"],
                lambda_=0.5,
                lr=0.001,
                decay=0.01,
            )
        return {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}, {}
    if unit["kind"] == "risk-control":
        config = load_protocol(root / "configs/protocol.yaml")
        spec = {
            **draft(root),
            "annualization": config.evaluation.annualization,
            "lookback": config.features.lookback_days,
        }
        return fit_case(unit["seed"], unit["model"], spec, config, unit["family"])
    handlers = {
        "A1a-calibration": fit_trajectory,
        "forecaster-calibration": calibrate_forecaster,
        "forecaster-control": forecaster_control,
        "policy-control": policy_control,
    }
    if unit["kind"] == "walk-fit":
        from aatc.study2.walk import fit_fold

        return fit_fold(root, unit)
    if unit["kind"] == "forecast-evaluation":
        from aatc.study2.forecast_evaluation import fit_year

        return fit_year(root, unit)
    if unit["kind"] not in handlers:
        raise ValueError("unknown unit handler")
    return handlers[unit["kind"]](root, unit)


def finalize(root: Path, step: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all registered datasets, never selecting a favorable seed or retrying failures."""
    if step == "A1a-calibration":
        return select_grid(records, draft(root))
    if step in ("A1a", "K"):
        from aatc.study2.production import finish_walk

        return finish_walk(root, step, records)
    if step == "scratch-A1a":
        return dict(
            passed=True,
            units=len(records),
            performance_computed=False,
            note="independent first fold: timings/arrays only, no OOS statistics",
        )
    if step == "forecaster-evaluation":
        from aatc.study2.forecast_evaluation import cost_bound, summarize
        from aatc.study2.production import arrays_for

        if not records:
            return dict(passed=True, execution="registered-unexecuted", cost=cost_bound(root))
        return summarize([arrays_for(root, step, r) for r in records], draft(root))
    if step == "forecaster-calibration":
        return {**records[0]["metrics"], "arrays_sha256": records[0]["arrays_sha256"]}
    if step == "forecaster-control":
        values = np.array([r["metrics"]["QLIKE_improvement"] for r in records])
        mean, se = float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))
        passed = mean > 2 * se
        return dict(
            synthetic_passed=passed,
            mean_QLIKE_improvement=mean,
            SE=se,
            forecaster="LSTM" if passed else "HAR-RV",
            passed=True,
            note="pre-registered HAR fallback is the sole failed-forecaster exception",
        )
    if step.startswith("risk-"):
        summary: dict[str, Any] = {}
        for variant in ("A1a", "A1b"):
            values = np.array([record["metrics"][variant] for record in records])
            mean = float(values.mean())
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            summary[variant] = dict(
                mean_delta_CEQ=mean,
                SE=se,
                passed=mean <= 2 * se if variant == "A1a" else mean > 2 * se,
                datasets=len(values),
                deltas=values.tolist(),
            )
        summary["passed"] = summary["A1a"]["passed"] and summary["A1b"]["passed"]
        summary["reason"] = "registered risk CEQ criteria: A1a<=+2SE, A1b>+2SE; no retries"
        return summary
    if step.startswith("controls-"):
        sequence = {
            r["unit"]["model"]: r["metrics"]["delta_sharpe"]
            for r in records
            if r["unit"]["control"] == "sequence"
        }
        noise = np.array(
            [r["metrics"]["delta_sharpe"] for r in records if r["unit"]["control"] == "noise"]
        )
        mean, se = float(noise.mean()), float(noise.std(ddof=1) / np.sqrt(len(noise)))
        return dict(
            passed=all(r["metrics"].get("passed", True) for r in records)
            and sequence["transformer"] > sequence["mlp"]
            and mean <= 2 * se,
            all_unit_verdicts=all(r["metrics"].get("passed", True) for r in records),
            sequence=sequence,
            noise_mean=mean,
            noise_SE=se,
            reason="registered sequence and one-sided noise gates; no retries",
        )
    return dict(passed=True, units=len(records), synthetic_only=True)
