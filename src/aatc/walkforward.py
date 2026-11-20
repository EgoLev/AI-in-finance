"""Expanding-window fitting, immutable fold records and a single continuous OOS simulation."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import platform
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import psutil
import torch
from joblib import Parallel, delayed, parallel_config
from joblib.externals.loky import get_reusable_executor

from aatc import ASSETS
from aatc.config import CPU_THREADS, ModelName, Protocol, load_protocol, protocol_sha256
from aatc.data.snapshot import load_snapshot
from aatc.data.view import MarketData
from aatc.execution import PROFILE_BASE_BYTES, WorkerPlan, choose_workers, estimated_worker_peak
from aatc.features.daily import daily_features
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs
from aatc.models.residual import study_models
from aatc.models.static import equal_weight, fit_static, passive_weights
from aatc.portfolio.simulator import combine, simulate
from aatc.schedule import build_schedule, holding_period_returns
from aatc.strategies.sleeves import sleeve_tensor
from aatc.training.trainer import predict, seed_ensemble, train_model

LOGGER = logging.getLogger(__name__)
Array = npt.NDArray[Any]
Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class PreparedMarket:
    market: MarketData
    daily: pd.DataFrame
    schedule: pd.DataFrame
    Q: torch.Tensor
    R: torch.Tensor


@dataclass(frozen=True)
class FoldData:
    year: int
    train_end: pd.Timestamp
    train: Batch
    test: Batch
    train_schedule: pd.DataFrame
    test_schedule: pd.DataFrame
    normalizer: Normalizer


def prepare_market(market: MarketData, config: Protocol) -> PreparedMarket:
    """Construct causal features/targets; realized outcomes are used only through later masks."""
    frames = {
        ticker: market.frame(ticker).loc[: pd.Timestamp(config.data.cutoff)]
        for ticker in market.tickers
    }
    bounded = MarketData(frames)
    daily = daily_features(bounded, config)
    schedule = build_schedule(bounded.calendar, config.schedule.primary_weekday)
    schedule = schedule.loc[schedule["evaluable"]].copy()
    inputs = build_inputs(
        daily, pd.DatetimeIndex(schedule["decision"]), config.features.lookback_days
    )
    schedule = schedule.loc[schedule["decision"].isin(inputs.decisions)].reset_index(drop=True)
    return PreparedMarket(
        bounded,
        daily,
        schedule,
        torch.tensor(sleeve_tensor(bounded, inputs.decisions, config)),
        torch.tensor(holding_period_returns(bounded, schedule)),
    )


def prepare_fold(data: PreparedMarket, config: Protocol, year: int) -> FoldData:
    """Train exits precede Y; test execution is in Y and its exit is within the snapshot cutoff."""
    prior = data.market.calendar[data.market.calendar.year < year]
    if not len(prior):
        raise ValueError("fold has no preceding training calendar")
    train_end = prior[-1]
    normalizer = Normalizer.fit(data.daily, train_end, config.features.zscore_clip)
    inputs = build_inputs(
        normalizer.transform(data.daily),
        pd.DatetimeIndex(data.schedule["decision"]),
        config.features.lookback_days,
    )
    if not inputs.decisions.equals(pd.DatetimeIndex(data.schedule["decision"])):
        raise ValueError("normalized availability differs from raw complete windows")
    x = torch.tensor(inputs.sequences)
    training = (data.schedule["exit"] <= train_end).to_numpy(copy=True)
    testing = (data.schedule["execution"].dt.year == year).to_numpy(copy=True)
    if int(training.sum()) < 2 or not testing.any():
        raise ValueError("fold needs training history and evaluable test decisions")
    return FoldData(
        year,
        train_end,
        (x[training], data.Q[training], data.R[training]),
        (x[testing], data.Q[testing], data.R[testing]),
        data.schedule.loc[training].copy(),
        data.schedule.loc[testing].copy(),
        normalizer,
    )


@dataclass(frozen=True)
class RunStore:
    folder: Path
    staging: Path

    def publish(self, name: str, blob: bytes) -> None:
        """Publish a complete file atomically/exclusively; never replace an existing artifact."""
        target = self.folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        self.staging.mkdir(parents=True, exist_ok=True)
        temporary = self.staging / uuid.uuid4().hex
        try:
            with temporary.open("xb") as handle:
                handle.write(blob)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def json(self, name: str, value: Any) -> None:
        """Create or verify identical immutable JSON, with UTF-8/LF bytes."""
        blob = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
        target = self.folder / name
        if target.exists():
            if target.read_bytes() != blob:
                raise ValueError(f"immutable artifact differs: {target}")
            return
        self.publish(name, blob)

    def npz(self, name: str, values: dict[str, Array]) -> None:
        """Publish aligned arrays once; a repeated request must contain identical arrays."""
        target = self.folder / name
        if target.exists():
            old = read_npz(target)
            if old.keys() != values.keys() or any(
                not np.array_equal(old[k], v) for k, v in values.items()
            ):
                raise ValueError(f"immutable arrays differ: {target}")
            return
        stream = io.BytesIO()
        np.savez(stream, allow_pickle=False, **values)
        self.publish(name, stream.getvalue())


def read_npz(path: Path) -> dict[str, Array]:
    """Read saved decision arrays without pickle or any fitting."""
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def repository_state() -> tuple[str, bool]:
    """Capture source identity before fitting; ignored run artifacts do not dirty the tree."""
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    return sha, dirty


def check_protocol(path: Path) -> tuple[Protocol, str]:
    """Refuse fitting unless the frozen protocol's raw bytes match its adjacent lock."""
    config = load_protocol(path)
    if not config.frozen:
        raise ValueError("walk-forward requires a frozen protocol")
    digest = protocol_sha256(path)
    lock = path.with_suffix(".lock")
    if not lock.exists() or lock.read_text(encoding="utf-8").strip() != digest:
        raise ValueError("protocol lock hash mismatch")
    return config, digest


def market_hash(market: MarketData) -> str:
    """Hash supplied frames and dates for immutable synthetic/real resume provenance."""
    digest = hashlib.sha256()
    for ticker in market.tickers:
        frame = market.frame(ticker)
        digest.update(ticker.encode())
        digest.update(json.dumps(frame.columns.tolist()).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def mini_design(config: Protocol) -> Protocol:
    """Explicitly test-only three-fold/two-seed/tiny-epoch design; frozen files are never edited."""
    return config.model_copy(
        update={
            "training": config.training.model_copy(
                update={
                    "seeds": config.training.seeds[:2],
                    "epochs": config.training.epochs.model_copy(
                        update={n: 2 for n in study_models(config)}
                    ),
                    "static_optimal": config.training.static_optimal.model_copy(
                        update={"steps": 3}
                    ),
                }
            ),
            "walkforward": config.walkforward.model_copy(
                update={"last_test_year": config.walkforward.first_test_year + 2}
            ),
        }
    )


def synthetic_market(config: Protocol) -> MarketData:
    """Generate clearly synthetic histories with a regime change, never real research outcomes."""
    first = config.walkforward.first_test_year
    dates = pd.bdate_range(f"{first - 4}-01-01", f"{first + 2}-12-31")
    rng = np.random.default_rng(713)
    frames = {}
    for i, ticker in enumerate(ASSETS):
        drift = np.where(dates.year < first + 1, (i + 1) * 0.00015, (4 - i) * 0.00025)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, len(dates)) + drift))
        opening = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.002, len(dates)))
        frames[ticker] = pd.DataFrame(
            {
                "Open": opening,
                "High": np.maximum(close, opening) * 1.01,
                "Low": np.minimum(close, opening) * 0.99,
                "Close": close,
                "Adj Close": close,
                "Volume": np.full(len(dates), 100000),
                "Dividends": np.zeros(len(dates)),
                "Stock Splits": np.zeros(len(dates)),
            },
            index=dates,
        )
    frames["^IRX"] = pd.DataFrame({"Close": np.ones(len(dates))}, index=dates)
    return MarketData(frames)


def _fit_seed(
    name: ModelName, seed: int, data: FoldData, b: torch.Tensor, config: Protocol, store: RunStore
) -> dict[str, Any]:
    """Fit only purged training decisions; cache complete same-fold OOS allocations atomically."""
    output = f"seeds/{name}_{seed}.npz"
    if (store.folder / output).exists():
        saved = read_npz(store.folder / output)
        return {
            "model": name,
            "seed": seed,
            "seconds": float(saved["seconds"]),
            "peak_bytes": int(saved["peak_bytes"]),
        }
    started = time.perf_counter()
    epochs = getattr(config.training.epochs, name)
    if epochs is None or config.training.lambda_ is None:
        raise ValueError("model training settings are not frozen")
    model = train_model(
        name, b, *data.train, config, lambda_=config.training.lambda_, epochs=epochs, seed=seed
    )
    alloc = predict(model, data.test[0])
    memory = psutil.Process().memory_info()
    peak = int(getattr(memory, "peak_wset", memory.rss))
    seconds = time.perf_counter() - started
    if (
        torch.get_num_threads() != CPU_THREADS
        or alloc.dtype != torch.float64
        or alloc.device.type != "cpu"
    ):
        raise ValueError("worker violated CPU/float64/single-thread execution")
    store.npz(
        output,
        {
            "allocations": alloc.numpy(),
            "seconds": np.array(seconds),
            "peak_bytes": np.array(peak, dtype=np.int64),
        },
    )
    return {"model": name, "seed": seed, "seconds": seconds, "peak_bytes": peak}


def run_fold(
    data: FoldData,
    config: Protocol,
    store: RunStore,
    spy_weight: float,
    workers: int | None = None,
    execution: WorkerPlan | None = None,
) -> dict[str, Any]:
    """Refit train-only anchor/normalizer, then freeze predictions for executions in this year."""
    marker = store.folder / "complete.json"
    if marker.exists():
        return cast(dict[str, Any], json.loads(marker.read_text(encoding="utf-8")))
    started = time.perf_counter()
    if config.training.lambda_ is None:
        raise ValueError("lambda is not frozen")
    b = fit_static(data.train[1], data.train[2], config, config.training.lambda_)
    store.json("anchor.json", {"logits": b.tolist(), "allocation": b.softmax(-1).tolist()})
    store.json(
        "normalizer.json",
        {
            "train_end": data.train_end.date().isoformat(),
            "mean": data.normalizer.mean.tolist(),
            "std": data.normalizer.std.tolist(),
            "features": data.normalizer.mean.index.tolist(),
        },
    )
    execution = execution or choose_workers(
        estimated_worker_peak(len(data.train[0])),
        max_workers=config.calibration.n_jobs if workers is None else workers,
    )
    LOGGER.info(
        "Fold %d: %d train / %d test; %d workers",
        data.year,
        len(data.train[0]),
        len(data.test[0]),
        execution.workers,
    )
    with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
        timings = Parallel(n_jobs=execution.workers, max_nbytes=None)(
            delayed(_fit_seed)(name, seed, data, b, config, store)
            for name in study_models(config)
            for seed in config.training.seeds
        )
    # Free the idle pool before sizing the next fold against available RAM.
    get_reusable_executor().shutdown(wait=True)
    allocs: dict[str, Array] = {
        "ew": equal_weight(len(data.test[0])).numpy(),
        "static_optimal": b.softmax(-1).expand(len(data.test[0]), -1).numpy(),
    }
    for name in study_models(config):
        members = []
        for seed in config.training.seeds:
            value = read_npz(store.folder / f"seeds/{name}_{seed}.npz")["allocations"]
            allocs[f"{name}_seed_{seed}"] = value
            members.append(torch.tensor(value))
        allocs[f"{name}_ensemble"] = seed_ensemble(members).numpy()
    positions = {
        name: combine(torch.tensor(value), data.test[1]).numpy() for name, value in allocs.items()
    }
    positions.update(
        {f"sleeve_{letter}": data.test[1][:, i].numpy() for i, letter in enumerate(("A", "B", "C"))}
    )
    positions.update(
        {
            name: passive_weights(len(data.test[0]), name, spy_weight).numpy()
            for name in ("spy", "60_40", "risk_matched")
        }
    )
    store.npz("allocations.npz", allocs)
    store.npz("positions.npz", positions)
    store.npz(
        "test.npz",
        {
            "Q": data.test[1].numpy(),
            "R": data.test[2].numpy(),
            **{
                key: data.test_schedule[key].to_numpy(dtype="datetime64[ns]")
                for key in ("decision", "execution", "exit")
            },
        },
    )
    result = {
        "year": data.year,
        "train_end": data.train_end.date().isoformat(),
        "train_last_exit": data.train_schedule["exit"].max().date().isoformat(),
        "train_rows": len(data.train[0]),
        "test_rows": len(data.test[0]),
        "execution": asdict(execution),
        "seed_timings": timings,
        "wall_seconds": time.perf_counter() - started,
    }
    store.json("complete.json", result)
    return result


def stitch_run(store: RunStore, years: list[int], config: Protocol) -> None:
    """Concatenate all test targets first, then simulate once per policy with continuous drift."""
    if (store.folder / "completion.json").exists():
        return
    started = time.perf_counter()
    test = [read_npz(store.folder / f"folds/{year}/test.npz") for year in years]
    dates = np.concatenate([r["execution"] for r in test])
    exits = np.concatenate([r["exit"] for r in test])
    if (
        len(np.unique(dates)) != len(dates)
        or not np.all(dates[1:] > dates[:-1])
        or not np.array_equal(exits[:-1], dates[1:])
    ):
        raise ValueError("stitched OOS periods must be unique, chronological and contiguous")
    R = np.concatenate([r["R"] for r in test])
    positions = [read_npz(store.folder / f"folds/{year}/positions.npz") for year in years]
    targets = {name: np.concatenate([r[name] for r in positions]) for name in positions[0]}
    store.npz("stitched/positions.npz", targets)
    store.npz(
        "stitched/data.npz",
        {
            "R": R,
            "Q": np.concatenate([r["Q"] for r in test]),
            "decision": np.concatenate([r["decision"] for r in test]),
            "execution": dates,
            "exit": exits,
        },
    )
    for name, value in targets.items():
        result = simulate(
            torch.tensor(value), torch.tensor(R), config.costs.kappa_bps_primary / 10000
        )
        store.npz(
            f"stitched/returns/{name}.npz",
            {
                key: getattr(result, key).numpy()
                for key in (
                    "net_returns",
                    "gross_returns",
                    "turnover",
                    "costs",
                    "pre_trade_weights",
                    "wealth",
                )
            },
        )
    records = [
        json.loads((store.folder / f"folds/{year}/complete.json").read_text(encoding="utf-8"))
        for year in years
    ]
    stitch_seconds = time.perf_counter() - started
    commands = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in (store.folder / "commands").glob("*.json")
    ]
    store.json(
        "completion.json",
        {
            "years": years,
            "periods": len(dates),
            "wall_seconds": sum(r["wall_seconds"] for r in commands) + stitch_seconds,
            "fold_fit_seconds": sum(r["wall_seconds"] for r in records),
            "stitch_seconds": stitch_seconds,
            "workers_by_fold": {str(r["year"]): r["execution"]["workers"] for r in records},
            "finished_utc": datetime.now(UTC).isoformat(),
        },
    )


def run_walkforward(
    *,
    protocol_path: Path = Path("configs/protocol.yaml"),
    root: Path = Path("results/runs"),
    fold: int | None = None,
    resume: str | None = None,
    synthetic: bool = False,
    workers: int | None = None,
) -> str:
    """Require clean frozen provenance, run requested/missing folds and finish a complete path."""
    command_started = time.perf_counter()
    command_started_utc = datetime.now(UTC).isoformat()
    config, protocol_hash = check_protocol(protocol_path)
    sha, dirty = repository_state()
    if dirty:
        raise ValueError("walk-forward requires a clean git tree")
    if synthetic:
        config = mini_design(config)
        market = synthetic_market(config)
    else:
        market = load_snapshot(config.data.snapshot_dir)
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    if fold is not None and fold not in years:
        raise ValueError("fold is outside the registered test years")
    run_id = resume or f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}_{sha[:7]}"
    if Path(run_id).name != run_id or (root / run_id).resolve().parent != root.resolve():
        raise ValueError("invalid run id")
    store = RunStore(root / run_id, root.parent / "cache/publication")
    identity = {
        "git_sha": sha,
        "dirty": False,
        "protocol_hash": protocol_hash,
        "data_hash": market_hash(market),
        "synthetic": synthetic,
        "seeds": list(config.training.seeds),
        "config": config.model_dump(mode="json", by_alias=True),
    }
    manifest_path = store.folder / "manifest.json"
    prepared: PreparedMarket | None = None
    first_execution: WorkerPlan | None = None
    if resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in identity.items()):
            raise ValueError("resume SHA/protocol/data/config provenance differs")
    else:
        if store.folder.exists():
            raise FileExistsError(store.folder)
        prepared = prepare_market(market, config)
        first_year = fold if fold is not None else years[0]
        count = int((prepared.schedule["exit"].dt.year < first_year).sum())
        first_execution = choose_workers(
            estimated_worker_peak(count),
            max_workers=config.calibration.n_jobs if workers is None else workers,
        )
        store.json(
            "manifest.json",
            {
                **identity,
                "started_utc": command_started_utc,
                "versions": {
                    name: version(name) for name in ("torch", "numpy", "pandas", "joblib", "psutil")
                },
                "python": platform.python_version(),
                "execution": {
                    **asdict(first_execution),
                    "scope": "initial fold pool; subsequent actual counts are in per-fold records",
                    "requested_workers": workers,
                    "actual_workers_records": "folds/*/complete.json",
                },
                "wall_seconds": None,
                "wall_time_record": (
                    "completion.json; commands/*.json and per-fold complete.json while incomplete"
                ),
            },
        )
    if (store.folder / "completion.json").exists():
        return run_id
    prepared = prepared if prepared is not None else prepare_market(market, config)
    calibration = json.loads(Path("results/calibration/lambda.json").read_text(encoding="utf-8"))
    fitted = []
    for year in [fold] if fold is not None else years:
        if (store.folder / f"folds/{year}/complete.json").exists():
            continue
        record = run_fold(
            prepare_fold(prepared, config, year),
            config,
            RunStore(store.folder / f"folds/{year}", store.staging),
            float(calibration["risk_matched_spy_weight"]),
            workers,
            first_execution
            if not resume and year == (fold if fold is not None else years[0])
            else None,
        )
        fitted.append(record)
    store.json(
        f"commands/{uuid.uuid4().hex}.json",
        {
            "started_utc": command_started_utc,
            "wall_seconds": time.perf_counter() - command_started,
            "scope": "data preparation and fold fitting; stitching timed separately",
            "workers_by_fold": {str(r["year"]): r["execution"]["workers"] for r in fitted},
        },
    )
    if all((store.folder / f"folds/{year}/complete.json").exists() for year in years):
        stitch_run(store, years, config)
    LOGGER.info("Run %s saved under %s", run_id, store.folder)
    return run_id


def estimate_runtime(
    first: dict[str, Any],
    rows_by_year: dict[int, int],
    *,
    available_bytes: int,
    total_bytes: int,
    max_workers: int,
    setup_seconds: float = 0,
) -> dict[str, Any]:
    """Extrapolate measured seed times by train rows and RAM concurrency, never using OOS metrics.

    Simulate the registered submission order on worker slots, using all-seed mean duration per
    model. Scale non-worker overhead with fold rows and add a 25% timing margin before the 8h gate.
    """
    records = first["seed_timings"]
    names = list(dict.fromkeys(r["model"] for r in records))
    means = {n: float(np.mean([r["seconds"] for r in records if r["model"] == n])) for n in names}

    def makespan(durations: list[float], count: int) -> float:
        slots = [0.0] * count
        for duration in durations:
            slot = min(range(count), key=lambda i: slots[i])
            slots[slot] += duration
        return max(slots)

    first_count = first["execution"]["workers"]
    original = makespan([means[r["model"]] for r in records], first_count)
    overhead = max(0.0, first["wall_seconds"] - original)
    observed_peak = max(r["peak_bytes"] for r in records)
    baseline = PROFILE_BASE_BYTES
    available = min(available_bytes, first["execution"]["available_bytes"])
    estimates = []
    for year, rows in sorted(rows_by_year.items()):
        scale = rows / first["train_rows"]
        peak = max(
            estimated_worker_peak(rows), int(baseline + max(0, observed_peak - baseline) * scale)
        )
        plan = choose_workers(
            peak, available_bytes=available, total_bytes=total_bytes, max_workers=max_workers
        )
        elapsed = makespan([means[r["model"]] * scale for r in records], plan.workers)
        seconds = 1.25 * (elapsed + overhead * max(1.0, scale) + setup_seconds)
        estimates.append(
            {
                "year": year,
                "train_rows": rows,
                "execution": asdict(plan),
                "estimated_seconds": seconds,
            }
        )
    total = sum(r["estimated_seconds"] for r in estimates)
    return {
        "method": "all-seed mean time; linear rows; RAM-bounded slots; 25% timing margin",
        "mean_seed_seconds": means,
        "observed_peak_bytes": observed_peak,
        "setup_seconds_per_command": setup_seconds,
        "folds": estimates,
        "estimated_seconds": total,
        "estimated_hours": total / 3600,
        "hard_stop_over_8h": total > 8 * 3600,
    }
