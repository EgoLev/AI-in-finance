"""Resumable execution of independent, synthetic or research-provided units."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from joblib import Parallel, delayed
from numpy.typing import NDArray

from aatc.execution import choose_workers
from aatc.study5 import provenance
from aatc.study5.units import Unit, UnitStore
from aatc.walkforward import repository_state, t10_lock

Arrays = dict[str, NDArray[Any]]
UnitFunction = Callable[[Unit], tuple[Arrays, dict[str, Any]]]

BLAS_THREAD_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_PACKAGE_NAMES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "torch",
    "pydantic",
    "joblib",
    "psutil",
    "scikit-learn",
    "scipy",
    "threadpoolctl",
)
FAMILY_L_ENV_LOCK_PATH = Path("environments/study5-family-l/uv.lock")
_MIB = 1024 * 1024


@dataclass(frozen=True)
class RunSpec:
    """Immutable specification for a resumable parallel Study 5 run."""

    name: str
    units: Sequence[Unit]
    function: UnitFunction
    peak_bytes: int
    max_workers: int
    config_hash: str = ""
    protocol_hash: str = ""
    seeds: Sequence[int] = ()
    input_hashes: dict[str, str] = field(default_factory=dict)
    on_complete: Callable[[Path], None] | None = None
    lock_hash: str = ""
    allow_dirty: bool = False
    extra_binding: dict[str, Any] = field(default_factory=dict)
    env_lock_sha256: str | None = None


@dataclass(frozen=True)
class Report:
    """Summary counts, elapsed time, and failure details returned by a run."""

    done: int
    pending: int
    reason: str
    session_id: str


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _pin_blas_threads() -> None:
    for var in BLAS_THREAD_VARS:
        os.environ[var] = "1"


def family_l_env_lock_sha256(root: str | Path = ".") -> str | None:
    """Return the LF-normalised SHA-256 of `environments/study5-family-l/uv.lock`, or `None`."""
    path = Path(root) / FAMILY_L_ENV_LOCK_PATH
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in _PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def validate_l_environment(manifest: dict[str, Any], env_lock: str | None) -> None:
    """Require the complete environment identity before accepting Family L artifacts."""
    packages = manifest.get("packages")
    if (
        not isinstance(env_lock, str)
        or len(env_lock) != 64
        or not isinstance(packages, dict)
        or any(
            not isinstance(packages.get(key), str) or not packages[key]
            for key in ("python", *_PACKAGE_NAMES)
        )
        or not isinstance(manifest.get("family_l_env_lock_sha256"), str)
    ):
        raise ValueError("incomplete Family L environment provenance")
    if manifest["family_l_env_lock_sha256"] != env_lock:
        raise ValueError("run manifest mismatch: family_l_env_lock_sha256 differs")
    for name, version in _package_versions().items():
        if packages[name] != version:
            raise ValueError(f"run manifest mismatch: package {name} version differs")


def _process_rss_mib() -> float:
    return round(psutil.Process().memory_info().rss / _MIB, 2)


def request_stop(run_dir: Path) -> None:
    """Create the graceful-stop sentinel file inside a run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "STOP").touch()


def stop_requested(run_dir: Path) -> bool:
    """Return True if a graceful-stop sentinel exists for the run."""
    return (run_dir / "STOP").exists()


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """Context manager acquiring an exclusive cross-platform lock for a run directory."""
    with t10_lock(run_dir / "launcher.lock"):
        yield


def _calculate(function: UnitFunction, unit: Unit) -> tuple[Unit, Arrays, dict[str, Any]]:
    _pin_blas_threads()
    try:
        import torch
    except ImportError:
        pass
    else:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    arrays, meta = function(unit)
    return unit, arrays, meta


def execute(
    spec: RunSpec,
    run_dir: Path,
    workers: int | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> Report:
    """Run pending units in bounded batches; record session start and end in UTC."""
    _pin_blas_threads()
    started = time.monotonic()
    sha = provenance.current_git_sha()
    _, dirty = repository_state()
    if not spec.allow_dirty and dirty:
        raise ValueError(
            "refusing to run with a dirty git working tree; commit changes or pass --scratch"
        )
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    if len(set(spec.units)) != len(spec.units):
        raise ValueError("duplicate units")
    plan = choose_workers(spec.peak_bytes, max_workers=spec.max_workers)
    n_workers = min(plan.workers, workers) if workers is not None else plan.workers
    run_dir = Path(run_dir)
    store = UnitStore(run_dir)
    session_id = uuid.uuid4().hex
    session = f"sessions/{session_id}"
    manifest_path = run_dir / "manifest.json"
    binding: dict[str, Any] = {
        "config_hash": spec.config_hash,
        "protocol_hash": spec.protocol_hash,
        "input_hashes": spec.input_hashes,
        **spec.extra_binding,
    }
    current_packages = _package_versions()
    current_env_lock = (
        spec.env_lock_sha256 if spec.env_lock_sha256 is not None else family_l_env_lock_sha256()
    )
    l_bearing = (
        spec.name in ("tuning_l", "controls_l")
        or "family_l_lock_sha256" in spec.extra_binding
        or any(unit.task in ("L1", "L2", "L3") for unit in spec.units)
    )
    existing: dict[str, Any] | None = None
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict) or any(
                existing.get(key) != value for key, value in binding.items()
            ):
                raise ValueError(
                    "run manifest mismatch: config, protocol, lock or input hashes differ"
                )
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            raise ValueError("invalid run manifest") from exc
        if existing.get("scratch", False) is False and (spec.allow_dirty or dirty):
            raise ValueError("refusing scratch or dirty resume of an official run")
        if l_bearing:
            validate_l_environment(existing, current_env_lock)
        if (
            "family_l_env_lock_sha256" in existing
            and existing.get("family_l_env_lock_sha256") != current_env_lock
        ):
            raise ValueError("run manifest mismatch: family_l_env_lock_sha256 differs")
        recorded_pkgs = existing.get("packages")
        if isinstance(recorded_pkgs, dict):
            for pkg_name, recorded_ver in recorded_pkgs.items():
                if pkg_name in current_packages and current_packages[pkg_name] != recorded_ver:
                    raise ValueError(
                        f"run manifest mismatch: package {pkg_name} version differs "
                        f"({recorded_ver!r} != {current_packages[pkg_name]!r})"
                    )
    elif store.completed():
        raise ValueError("run manifest missing for existing units")
    provenance.check_finished_units(store, run_dir, sha, spec.lock_hash)
    if (
        existing is not None
        and existing.get("lock_sha256") is not None
        and existing.get("lock_sha256") != spec.lock_hash
    ):
        raise ValueError("run manifest mismatch: lock_sha256 differs")
    pending = [unit for unit in spec.units if not store.done(unit)]
    if not manifest_path.exists():
        store.store.json(
            "manifest.json",
            {
                "git_sha": sha,
                "dirty": dirty,
                "scratch": spec.allow_dirty,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": current_packages["torch"],
                "packages": current_packages,
                "family_l_env_lock_sha256": current_env_lock,
                "config_hash": spec.config_hash,
                "protocol_hash": spec.protocol_hash,
                "lock_sha256": spec.lock_hash,
                "input_hashes": spec.input_hashes,
                "peak_bytes": spec.peak_bytes,
                "workers": n_workers,
                "dtype": "float64",
                "device": "cpu",
                "seeds": list(spec.seeds),
                **spec.extra_binding,
            },
        )
    store.store.json(
        f"{session}/start.json",
        {
            "time": _now(),
            "workers": n_workers,
            "peak_bytes": spec.peak_bytes,
            "rss_mib": _process_rss_mib(),
            "git_sha": sha,
            "dirty": dirty,
            "lock_sha256": spec.lock_hash,
            "units_done": 0,
            "pending": len(pending),
            "reason": "started",
        },
    )
    completed = 0
    reason = "completed"
    error: str | None = None
    try:
        if n_workers == 1:
            for unit in list(pending):
                if stop_requested(run_dir) or (stop_check is not None and stop_check()):
                    reason = "stopped"
                    break
                _, arrays, meta = _calculate(spec.function, unit)
                if "git_sha" in meta or "lock_sha256" in meta:
                    raise ValueError("unit metadata contains reserved provenance keys")
                store.write(unit, arrays, {**meta, "git_sha": sha, "lock_sha256": spec.lock_hash})
                pending.remove(unit)
                completed += 1
        else:
            stopped = False

            def lazy() -> Iterator[Any]:
                """Dispatch one unit at a time; a stop request ends dispatching only."""
                nonlocal stopped
                for unit in list(pending):
                    if stop_requested(run_dir) or (stop_check is not None and stop_check()):
                        stopped = True
                        return
                    yield delayed(_calculate)(spec.function, unit)

            results = Parallel(
                n_jobs=n_workers,
                backend="loky",
                return_as="generator_unordered",
                pre_dispatch=str(n_workers),
            )(lazy())
            for unit, arrays, meta in results:
                if "git_sha" in meta or "lock_sha256" in meta:
                    raise ValueError("unit metadata contains reserved provenance keys")
                store.write(unit, arrays, {**meta, "git_sha": sha, "lock_sha256": spec.lock_hash})
                pending.remove(unit)
                completed += 1
            if stopped:
                reason = "stopped"
        if reason == "completed" and not pending and spec.on_complete is not None:
            spec.on_complete(run_dir)
    except KeyboardInterrupt:
        reason = "interrupted"
    except BaseException as exc:
        reason = "failed"
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall_seconds = round(max(0.0, time.monotonic() - started), 6)
        store.store.json(
            f"{session}/end.json",
            {
                "time": _now(),
                "workers": n_workers,
                "units_done": completed,
                "wall_seconds": wall_seconds,
                "rss_mib": _process_rss_mib(),
                "reason": reason,
                "error": error,
            },
        )
    if reason == "completed" and not pending and not (run_dir / "completion.json").exists():
        records = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((run_dir / "sessions").glob("*/end.json"))
        ]
        store.store.json(
            "completion.json",
            {
                "time": _now(),
                "git_sha": sha,
                "dirty": dirty,
                "lock_sha256": spec.lock_hash,
                "total_units": len(spec.units),
                "sessions": len(records),
                "total_wall_seconds": round(
                    sum(float(record.get("wall_seconds", 0.0)) for record in records), 6
                ),
                "max_rss_mib": max(
                    (float(record.get("rss_mib", 0.0)) for record in records), default=0.0
                ),
                "workers_by_session": [int(record.get("workers", 0)) for record in records],
            },
        )
    return Report(completed, len(pending), reason, session_id)


def status(run_dir: Path, units: Sequence[Unit]) -> dict[str, Any]:
    """Report progress and elapsed UTC time for the most recent session."""
    store = UnitStore(run_dir)
    groups: dict[str, dict[str, dict[str, int]]] = {}
    done = 0
    for unit in units:
        group = groups.setdefault(unit.task, {}).setdefault(
            str(unit.fold), {"done": 0, "pending": 0}
        )
        finished = store.done(unit)
        group["done" if finished else "pending"] += 1
        done += int(finished)
    elapsed = None
    eta = None
    starts = list((run_dir / "sessions").glob("*/start.json"))
    if starts:
        start = max(starts, key=lambda p: p.stat().st_mtime_ns)
        record = json.loads(start.read_text(encoding="utf-8"))
        end_path = start.parent / "end.json"
        end = json.loads(end_path.read_text(encoding="utf-8")) if end_path.exists() else None
        now = datetime.fromisoformat(end["time"]) if end else datetime.now(UTC)
        elapsed = max(0.0, (now - datetime.fromisoformat(record["time"])).total_seconds())
        finished_session = (
            end["units_done"] if end else max(0, record["pending"] - (len(units) - done))
        )
        if finished_session:
            eta = elapsed * (len(units) - done) / finished_session
    try:
        with t10_lock(run_dir / "launcher.lock", create=False):
            locked = False
    except ValueError:
        locked = True
    return {
        "tasks": groups,
        "total": len(units),
        "done": done,
        "pending": len(units) - done,
        "elapsed": elapsed,
        "eta": eta,
        "locked": locked,
    }
