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
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import import_module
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
from aatc.execution import (
    GIB,
    PROFILE_BASE_BYTES,
    WorkerPlan,
    choose_workers,
    estimated_worker_peak,
)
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
SCRATCH_RUN = "20261120T181513865292Z_3894da2"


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


def artifact_hashes(folder: Path) -> dict[str, str]:
    """Hash complete immutable artifacts, excluding publication staging and session logs."""
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix in (".json", ".npz")
    }


def verify_hashes(folder: Path, hashes: dict[str, str]) -> None:
    """Refuse missing or changed previously completed outputs, without calculating performance."""
    for name, digest in hashes.items():
        path = folder / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"artifact hash mismatch: {path}")


def verify_fold(folder: Path) -> dict[str, Any]:
    """Validate the completion marker before skipping an already completed fold."""
    record = cast(dict[str, Any], json.loads((folder / "complete.json").read_text("utf-8")))
    verify_hashes(folder, record["artifact_hashes"])
    return record


def recover_sessions(store: RunStore, detected_utc: str) -> None:
    """Under the T10 process lock, acknowledge lost sessions without inventing their end time."""
    for start in (store.folder / "sessions").glob("*/start.json"):
        if not any((start.parent / name).exists() for name in ("end.json", "recovered.json")):
            RunStore(start.parent, store.staging).json(
                "recovered.json",
                {
                    "status": "process_lost",
                    "end_utc": None,
                    "detected_utc": detected_utc,
                    "note": "Abrupt termination: exact end unknown; complete outputs retained.",
                },
            )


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
    on_execution: Callable[[WorkerPlan], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Refit train-only anchor/normalizer, then freeze predictions for executions in this year."""
    marker = store.folder / "complete.json"
    if marker.exists():
        return verify_fold(store.folder)
    started = time.perf_counter()
    if config.training.lambda_ is None:
        raise ValueError("lambda is not frozen")
    anchor = store.folder / "anchor.json"
    b = (
        torch.tensor(json.loads(anchor.read_text("utf-8"))["logits"], dtype=torch.float64)
        if anchor.exists()
        else fit_static(data.train[1], data.train[2], config, config.training.lambda_)
    )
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
    if on_execution is not None:
        on_execution(execution)
    LOGGER.info(
        "Fold %d: %d train / %d test; %d workers",
        data.year,
        len(data.train[0]),
        len(data.test[0]),
        execution.workers,
    )
    jobs = [(name, seed) for name in study_models(config) for seed in config.training.seeds]
    cached = [
        (name, seed) for name, seed in jobs if (store.folder / f"seeds/{name}_{seed}.npz").exists()
    ]
    missing = [(name, seed) for name, seed in jobs if (name, seed) not in cached]
    timings = [_fit_seed(name, seed, data, b, config, store) for name, seed in cached]
    if on_progress is not None:
        on_progress(len(timings), len(jobs))
    succeeded = False
    results: Generator[dict[str, Any], None, None] | None = None
    try:
        with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
            results = Parallel(
                n_jobs=execution.workers, max_nbytes=None, return_as="generator_unordered"
            )(delayed(_fit_seed)(name, seed, data, b, config, store) for name, seed in missing)
            for result in results:
                timings.append(result)
                if on_progress is not None:
                    on_progress(len(timings), len(jobs))
        succeeded = True
    finally:
        # Close joblib's producer before touching its executor: callbacks may still submit jobs.
        # reuse=True keeps the active pool's parameters instead of trying to resize/replace it.
        try:
            if results is not None:
                results.close()
        finally:
            if execution.workers > 1:
                get_reusable_executor(reuse=True).shutdown(wait=True, kill_workers=not succeeded)
    timings.sort(key=lambda r: jobs.index((r["model"], r["seed"])))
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
        "artifact_hashes": artifact_hashes(store.folder),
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
    commands = []
    for path in (store.folder / "commands").glob("*.json"):
        end = store.folder / f"sessions/{path.stem}/end.json"
        # Closed sessions include failed stitching; the current command is timed before stitching.
        commands.append(json.loads((end if end.exists() else path).read_text("utf-8")))
    lost_sessions = list((store.folder / "sessions").glob("*/recovered.json"))
    store.json(
        "completion.json",
        {
            "years": years,
            "periods": len(dates),
            "wall_seconds": sum(r["wall_seconds"] for r in commands) + stitch_seconds,
            "wall_seconds_complete": not lost_sessions,
            "wall_time_note": "Known session time; lower bound if a crash lost timing.",
            "fold_fit_seconds": sum(r["wall_seconds"] for r in records),
            "stitch_seconds": stitch_seconds,
            "workers_by_fold": {str(r["year"]): r["execution"]["workers"] for r in records},
            "finished_utc": datetime.now(UTC).isoformat(),
            "artifact_hashes": {
                **{
                    f"stitched/{k}": v
                    for k, v in artifact_hashes(store.folder / "stitched").items()
                },
                **{
                    f"folds/{year}/complete.json": hashlib.sha256(
                        (store.folder / f"folds/{year}/complete.json").read_bytes()
                    ).hexdigest()
                    for year in years
                },
                "manifest.json": hashlib.sha256(
                    (store.folder / "manifest.json").read_bytes()
                ).hexdigest(),
                **{f"checks/{k}": v for k, v in artifact_hashes(store.folder / "checks").items()},
            },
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
    t10: bool = False,
    reference: Path | None = None,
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
        **({"purpose": "t10"} if t10 else {}),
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
        if t10 and not synthetic:
            first_execution = measured_execution(first_year, count, config.calibration.n_jobs)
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
                    "scope": "Launch RAM plan; actual pools are recorded per session and fold",
                    "requested_workers": workers,
                    "actual_workers_records": "folds/*/complete.json",
                    "session_worker_records": "sessions/*/folds/*.json",
                },
                "wall_seconds": None,
                "wall_time_record": (
                    "completion.json; commands/*.json and per-fold complete.json while incomplete"
                ),
            },
        )
    if (store.folder / "completion.json").exists():
        verify_hashes(
            store.folder,
            json.loads((store.folder / "completion.json").read_text("utf-8"))["artifact_hashes"],
        )
        return run_id
    session_id = uuid.uuid4().hex
    session = RunStore(store.folder / f"sessions/{session_id}", store.staging)
    recover_sessions(store, command_started_utc)
    memory = psutil.virtual_memory()
    session.json(
        "start.json",
        {
            "start_utc": command_started_utc,
            "host": platform.node(),
            "pid": os.getpid(),
            "process_create_time": psutil.Process().create_time(),
            "free_ram_bytes": int(memory.available),
            "total_ram_bytes": int(memory.total),
            "git_sha": sha,
            "run_id": run_id,
            "resume": resume is not None,
        },
    )
    plans: dict[str, Any] = {}
    outcome, failure = "interrupted", None
    LOGGER.info(
        "run_id=%s session=%s host=%s free_RAM=%.3f GiB",
        run_id,
        session_id,
        platform.node(),
        memory.available / GIB,
    )
    try:
        prepared = prepared if prepared is not None else prepare_market(market, config)
        calibration = json.loads(
            Path("results/calibration/lambda.json").read_text(encoding="utf-8")
        )
        total_jobs = len(years) * len(study_models(config)) * len(config.training.seeds)
        initial_jobs = sum(
            len(list((store.folder / f"folds/{y}/seeds").glob("*.npz"))) for y in years
        )
        for year in [fold] if fold is not None else years:
            fold_folder = store.folder / f"folds/{year}"
            if (fold_folder / "complete.json").exists():
                verify_fold(fold_folder)
            else:

                def on_execution(plan: WorkerPlan, year: int = year) -> None:
                    plans[str(year)] = asdict(plan)
                    session.json(
                        f"folds/{year}.json",
                        {"planned_utc": datetime.now(UTC).isoformat(), **asdict(plan)},
                    )

                def on_progress(done: int, total: int, year: int = year) -> None:
                    finished = sum(
                        len(list((store.folder / f"folds/{y}/seeds").glob("*.npz"))) for y in years
                    )
                    elapsed = time.perf_counter() - command_started
                    eta = (
                        remaining_runtime(store.folder, plans[str(year)]["available_bytes"])
                        if t10 and not synthetic
                        else elapsed * (total_jobs - finished) / max(1, finished - initial_jobs)
                    )
                    LOGGER.info(
                        "Fold %d jobs %d/%d; run %d/%d; elapsed %.1f min; rough ETA %.1f h",
                        year,
                        done,
                        total,
                        finished,
                        total_jobs,
                        elapsed / 60,
                        eta / 3600 if eta is not None else float("nan"),
                    )

                fold_data = prepare_fold(prepared, config, year)
                execution = (
                    measured_execution(year, len(fold_data.train[0]), config.calibration.n_jobs)
                    if t10 and not synthetic
                    else first_execution
                    if not resume and year == years[0]
                    else None
                )
                run_fold(
                    fold_data,
                    config,
                    RunStore(fold_folder, store.staging),
                    float(calibration["risk_matched_spy_weight"]),
                    workers,
                    execution,
                    on_execution,
                    on_progress,
                )
            if t10 and year == years[0]:
                compare_first_fold(store, reference or root / SCRATCH_RUN, config)
        store.json(
            f"commands/{session_id}.json",
            {
                "started_utc": command_started_utc,
                "wall_seconds": time.perf_counter() - command_started,
                "scope": "data preparation and fold fitting; stitching timed separately",
                "workers_by_fold": {year: plan["workers"] for year, plan in plans.items()},
            },
        )
        if all((store.folder / f"folds/{year}/complete.json").exists() for year in years):
            stitch_run(store, years, config)
        outcome = "complete" if (store.folder / "completion.json").exists() else "partial"
    except BaseException as error:
        outcome, failure = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            repr(error),
        )
        raise
    finally:
        elapsed = time.perf_counter() - command_started
        if not (store.folder / f"commands/{session_id}.json").exists():
            store.json(
                f"commands/{session_id}.json",
                {
                    "started_utc": command_started_utc,
                    "wall_seconds": elapsed,
                    "scope": "interrupted/failed command, complete artifacts retained",
                    "workers_by_fold": {year: plan["workers"] for year, plan in plans.items()},
                },
            )
        session.json(
            "end.json",
            {
                "start_utc": command_started_utc,
                "end_utc": datetime.now(UTC).isoformat(),
                "host": platform.node(),
                "status": outcome,
                "error": failure,
                "wall_seconds": elapsed,
                "free_ram_bytes": int(psutil.virtual_memory().available),
                "workers_by_fold": {year: plan["workers"] for year, plan in plans.items()},
            },
        )
    LOGGER.info("Run %s saved under %s", run_id, store.folder)
    return run_id


def compare_first_fold(store: RunStore, reference: Path, config: Protocol) -> None:
    """Immediately compare raw first-fold allocations byte-for-byte; never compute a metric."""
    year = config.walkforward.first_test_year
    reference_manifest = json.loads((reference / "manifest.json").read_text("utf-8"))
    current_manifest = json.loads((store.folder / "manifest.json").read_text("utf-8"))
    for key in ("protocol_hash", "data_hash", "config", "seeds", "synthetic"):
        if reference_manifest[key] != current_manifest[key]:
            raise ValueError(f"fold-{year} reference provenance differs: {key}")
    hashes = {}
    for name in study_models(config):
        for seed in config.training.seeds:
            relative = f"folds/{year}/seeds/{name}_{seed}.npz"
            actual = read_npz(store.folder / relative)["allocations"]
            expected = read_npz(reference / relative)["allocations"]
            if (
                actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or actual.tobytes() != expected.tobytes()
            ):
                raise ValueError(
                    f"STOP: fold-{year} byte reproducibility mismatch: {name} seed {seed}"
                )
            hashes[f"{name}_{seed}"] = hashlib.sha256(actual.tobytes()).hexdigest()
    store.json(
        f"checks/fold{year}.json",
        {
            "passed": True,
            "reference_run_id": reference.name,
            "comparison": "raw allocation dtype, shape and C-order bytes; no performance metrics",
            "allocation_sha256": hashes,
        },
    )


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


def saved_runtime(
    available_bytes: int,
    *,
    results: Path = Path("results"),
    rows_by_year: dict[int, int] | None = None,
    max_workers: int | None = None,
    total_bytes: int | None = None,
) -> dict[str, Any]:
    """Counterfactual RAM budget using only saved T09 timing/peak/row measurements.

    D-040 changes only the hypothetical launch RAM input to the original estimator. Measured
    worker count, timing, peak, overhead, train rows and the 25% timing margin stay unchanged.
    The budget is assumed available at every fold start; actual pools still resample live RAM.
    """
    probe = json.loads((results / "runtime_probe.json").read_text("utf-8"))
    saved = json.loads((results / "runtime_estimate.json").read_text("utf-8"))
    first = probe["first_fold"]
    first = {**first, "execution": {**first["execution"], "available_bytes": available_bytes}}
    return estimate_runtime(
        first,
        {r["year"]: r["train_rows"] for r in saved["folds"]}
        if rows_by_year is None
        else rows_by_year,
        available_bytes=available_bytes,
        total_bytes=first["execution"]["total_bytes"] if total_bytes is None else total_bytes,
        max_workers=first["execution"]["max_workers"] if max_workers is None else max_workers,
        setup_seconds=saved["setup_seconds_per_command"],
    )


def measured_execution(year: int, train_rows: int, ceiling: int) -> WorkerPlan:
    """Apply the existing measured T09 peak estimator to live RAM at this T10 fold start."""
    memory = psutil.virtual_memory()
    estimate = saved_runtime(
        int(memory.available),
        rows_by_year={year: train_rows},
        max_workers=ceiling,
        total_bytes=int(memory.total),
    )
    return WorkerPlan(**estimate["folds"][0]["execution"])


def remaining_runtime(folder: Path, available_bytes: int) -> float | None:
    """Rough remaining ETA from saved timing weights and complete jobs, with no new probe."""
    try:
        estimate = saved_runtime(available_bytes)
    except MemoryError:
        return None
    probe = json.loads(Path("results/runtime_probe.json").read_text("utf-8"))
    jobs = probe["first_fold"]["seed_timings"]
    means = estimate["mean_seed_seconds"]
    total_weight = sum(means[r["model"]] for r in jobs)
    seconds = 0.0
    for fold in estimate["folds"]:
        base = folder / f"folds/{fold['year']}"
        if (base / "complete.json").exists():
            continue
        remaining_weight = sum(
            means[r["model"]]
            for r in jobs
            if not (base / f"seeds/{r['model']}_{r['seed']}.npz").exists()
        )
        seconds += fold["estimated_seconds"] * remaining_weight / total_weight
    return seconds


@contextmanager
def t10_lock(path: Path, *, create: bool = True) -> Iterator[None]:
    """OS-held exclusive lock; automatically released even when the process crashes."""
    if not create and not path.exists():
        yield
        return
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b" if create else "rb") as handle:
        if create and path.stat().st_size == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError("another T10 session is already active") from error
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl = import_module("fcntl")

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError("another T10 session is already active") from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def t10_process_state(cache: Path) -> dict[str, Any]:
    """Inspect leases and PID creation identity without creating/clearing any files."""
    active = False
    for name in ("t10.lock", "t10-launcher.lock"):
        try:
            with t10_lock(cache / name, create=False):
                pass
        except ValueError:
            active = True
    path = cache / "t10-launcher.json"
    owner = json.loads(path.read_text("utf-8")) if path.exists() else {}
    alive = False
    if owner.get("host") == platform.node() and "pid" in owner:
        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            alive = psutil.Process(owner["pid"]).create_time() == owner.get("create_time")
    return {
        "active": active,
        "launcher_pid": owner.get("pid") if alive else None,
        "stale_launcher": owner.get("state") == "running" and not alive,
        "launcher_start_utc": owner.get("start_utc") if active and alive else None,
    }


def t10_elapsed(folder: Path | None, state: dict[str, Any]) -> tuple[float, bool]:
    """Sum recorded active-session time; idle gaps and unknown crash durations are not invented."""
    now = datetime.now(UTC)
    elapsed = 0.0
    known = True
    starts = list((folder / "sessions").glob("*/start.json")) if folder else []
    for path in starts:
        end = path.with_name("end.json")
        if end.exists():
            elapsed += float(json.loads(end.read_text("utf-8"))["wall_seconds"])
        else:
            start = json.loads(path.read_text("utf-8"))
            live = False
            if state["active"] and start.get("host") == platform.node():
                try:
                    born = psutil.Process(start["pid"]).create_time()
                    live = born == start.get("process_create_time")
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            if live:
                elapsed += max(
                    0, (now - datetime.fromisoformat(start["start_utc"])).total_seconds()
                )
            else:
                known = False
    if not starts and state.get("launcher_start_utc"):
        elapsed = max(
            0, (now - datetime.fromisoformat(state["launcher_start_utc"])).total_seconds()
        )
    return elapsed, known


def find_t10(root: Path) -> Path | None:
    """Find the sole T10 manifest; never mistake the scratch probe for a production run."""
    candidates = [
        p.parent
        for p in sorted(root.glob("*/manifest.json"))
        if json.loads(p.read_text("utf-8")).get("purpose") == "t10"
    ]
    if len(candidates) > 1:
        raise ValueError("multiple T10 runs exist; refusing ambiguous automatic resume")
    return candidates[0] if candidates else None


def t10_status(root: Path = Path("results/runs")) -> dict[str, Any]:
    """Verify job/fold/hash coverage without fitting or evaluating performance."""
    folder = find_t10(root)
    config = (
        Protocol.model_validate(json.loads((folder / "manifest.json").read_text("utf-8"))["config"])
        if folder is not None
        else load_protocol()
    )
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    jobs = [(name, seed) for name in study_models(config) for seed in config.training.seeds]
    finished = 0
    folds = []
    per_fold = []
    # A completion marker published during this poll is picked up on the next poll. This avoids
    # comparing a new completion marker with older partial counts while training finishes.
    complete = folder is not None and (folder / "completion.json").exists()
    if folder is not None:
        for year in years:
            fold_folder = folder / f"folds/{year}"
            fold_complete = (fold_folder / "complete.json").exists()
            count = 0
            for name, seed in jobs:
                path = fold_folder / f"seeds/{name}_{seed}.npz"
                if path.exists():
                    a = read_npz(path)["allocations"]
                    if (
                        a.dtype != np.float64
                        or a.ndim != 2
                        or a.shape[1] != 3
                        or not np.isfinite(a).all()
                    ):
                        raise ValueError(f"invalid completed seed output: {path}")
                    finished += 1
                    count += 1
            if fold_complete:
                record = verify_fold(fold_folder)
                expected = {f"seeds/{name}_{seed}.npz" for name, seed in jobs}
                if not expected.issubset(record["artifact_hashes"]):
                    raise ValueError(f"fold {year} seed hashes incomplete")
                folds.append(year)
            per_fold.append(
                {
                    "year": year,
                    "finished_jobs": count,
                    "total_jobs": len(jobs),
                    "complete": fold_complete,
                }
            )
    else:
        per_fold = [
            {"year": year, "finished_jobs": 0, "total_jobs": len(jobs), "complete": False}
            for year in years
        ]
    check_path = folder / f"checks/fold{years[0]}.json" if folder else None
    checked = False
    if check_path is not None and check_path.exists():
        assert folder is not None
        check = json.loads(check_path.read_text("utf-8"))
        expected_hashes = {
            f"{name}_{seed}": hashlib.sha256(
                read_npz(folder / f"folds/{years[0]}/seeds/{name}_{seed}.npz")[
                    "allocations"
                ].tobytes()
            ).hexdigest()
            for name, seed in jobs
        }
        checked = check["passed"] is True and check["allocation_sha256"] == expected_hashes
        if not checked:
            raise ValueError("fold-2013 reproducibility check is invalid")
    if complete:
        assert folder is not None
        completion = json.loads((folder / "completion.json").read_text("utf-8"))
        verify_hashes(folder, completion["artifact_hashes"])
        if folds != years or finished != len(years) * len(jobs) or not checked:
            raise ValueError("T10 completion is missing folds, seeds or the 2013 check")
    state = t10_process_state(root.parent / "cache")
    elapsed, elapsed_known = t10_elapsed(folder, state)
    try:
        eta = (
            remaining_runtime(folder, int(psutil.virtual_memory().available))
            if folder
            else saved_runtime(int(psutil.virtual_memory().available))["estimated_seconds"]
        )
    except MemoryError:
        eta = None
    return {
        "run_id": folder.name if folder else None,
        "complete": complete,
        "finished_jobs": finished,
        "total_jobs": len(years) * len(jobs),
        "remaining_jobs": len(years) * len(jobs) - finished,
        "completed_folds": folds,
        "fold2013_check_passed": checked,
        "hashes_verified": complete,
        "per_fold": per_fold,
        "current_fold": next((r["year"] for r in per_fold if not r["complete"]), None)
        if folder
        else None,
        "elapsed_seconds": elapsed,
        "elapsed_time_complete": elapsed_known,
        "rough_eta_seconds": 0.0 if complete else eta,
        **state,
    }


def t10_preflight() -> dict[str, Any]:
    """Read-only lock/source/RAM/estimate check; never starts a walk-forward or a new probe."""
    check_protocol(Path("configs/protocol.yaml"))
    if t10_process_state(Path("results/cache"))["active"]:
        raise ValueError("another T10 process is active; refusing to start")
    if repository_state()[1]:
        raise ValueError("T10 requires a clean git tree")
    memory = psutil.virtual_memory()
    try:
        hours = saved_runtime(int(memory.available))["estimated_hours"]
    except MemoryError:
        hours = None
    return {
        "free_ram_gib": memory.available / GIB,
        "total_ram_gib": memory.total / GIB,
        "estimated_hours": hours,
        "worker_ceiling": load_protocol().calibration.n_jobs,
        "estimate_note": "saved T09 measurements; constant free RAM per fold; 25% timing margin",
    }


def start_t10(
    *,
    root: Path = Path("results/runs"),
    synthetic: bool = False,
    reference: Path | None = None,
    workers: int | None = None,
) -> str:
    """One command creates/resumes T10 under an OS lock, with persistent UTF-8 progress logging.

    Real execution uses the frozen worker ceiling and resizes against live RAM each fold. The
    fixture arguments exist for offline interruption/reproducibility tests, never CLI options.
    """
    cache = root.parent / "cache"
    with t10_lock(cache / "t10.lock"):
        _, digest = check_protocol(Path("configs/protocol.yaml"))
        sha, dirty = repository_state()
        if dirty:
            raise ValueError("T10 requires a clean git tree")
        folder = find_t10(root)
        if folder is not None:
            manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
            if manifest["git_sha"] != sha or manifest["protocol_hash"] != digest:
                raise ValueError("T10 resume source/protocol provenance differs")
            recover_sessions(RunStore(folder, cache / "publication"), datetime.now(UTC).isoformat())
        if folder is not None and t10_status(root)["complete"]:
            LOGGER.info(
                "DONE run_id=%s (all jobs, hashes and fold-2013 check verified)", folder.name
            )
            return folder.name
        reference = reference or root / SCRATCH_RUN
        if not (reference / "folds/2013/complete.json").exists():
            raise ValueError(f"T10 requires the original completed scratch fold: {reference}")
        handler = logging.FileHandler(cache / "t10-progress.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
        try:
            return run_walkforward(
                root=root,
                resume=folder.name if folder else None,
                synthetic=synthetic,
                workers=workers,
                t10=True,
                reference=reference,
            )
        except BaseException:
            LOGGER.exception(
                "T10 stopped; complete jobs are retained. Use the same command to resume."
            )
            raise
        finally:
            LOGGER.removeHandler(handler)
            handler.close()
