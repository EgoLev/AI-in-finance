"""Resumable execution of independent, synthetic or research-provided units."""

from __future__ import annotations

import json
import platform
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from numpy.typing import NDArray

from aatc.execution import choose_workers
from aatc.study5 import provenance
from aatc.study5.units import Unit, UnitStore
from aatc.walkforward import repository_state, t10_lock

Arrays = dict[str, NDArray[Any]]
UnitFunction = Callable[[Unit], tuple[Arrays, dict[str, Any]]]


@dataclass(frozen=True)
class RunSpec:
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


@dataclass(frozen=True)
class Report:
    done: int
    pending: int
    reason: str
    session_id: str


def _now() -> str:
    return datetime.now(UTC).isoformat()


def request_stop(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "STOP").touch()


def stop_requested(run_dir: Path) -> bool:
    return (run_dir / "STOP").exists()


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    with t10_lock(run_dir / "launcher.lock"):
        yield


def _calculate(function: UnitFunction, unit: Unit) -> tuple[Unit, Arrays, dict[str, Any]]:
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
    sha = provenance.current_git_sha()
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
    binding = {
        "config_hash": spec.config_hash,
        "protocol_hash": spec.protocol_hash,
        "input_hashes": spec.input_hashes,
    }
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(existing.get(key) != value for key, value in binding.items()):
                raise ValueError("run manifest mismatch: config, protocol or input hashes differ")
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            raise ValueError("invalid run manifest") from exc
    elif store.completed():
        raise ValueError("run manifest missing for existing units")
    provenance.check_finished_units(store, run_dir, sha, spec.lock_hash)
    pending = [unit for unit in spec.units if not store.done(unit)]
    _, dirty = repository_state()
    if not (run_dir / "manifest.json").exists():
        try:
            import torch
        except ImportError:
            torch_version = None
        else:
            torch_version = str(torch.__version__)
        store.store.json(
            "manifest.json",
            {
                "git_sha": sha,
                "dirty": dirty,
                "python": platform.python_version(),
                "numpy": np.__version__,
                "torch": torch_version,
                "config_hash": spec.config_hash,
                "protocol_hash": spec.protocol_hash,
                "input_hashes": spec.input_hashes,
                "workers": n_workers,
                "dtype": "float64",
                "device": "cpu",
                "seeds": list(spec.seeds),
            },
        )
    store.store.json(
        f"{session}/start.json",
        {
            "time": _now(),
            "workers": n_workers,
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
        store.store.json(
            f"{session}/end.json",
            {
                "time": _now(),
                "workers": n_workers,
                "units_done": completed,
                "reason": reason,
                "error": error,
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
