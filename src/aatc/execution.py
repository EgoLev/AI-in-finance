"""RAM-bounded CPU execution; worker counts never select or alter research results."""

from __future__ import annotations

from dataclasses import dataclass

import psutil

from aatc.config import CPU_THREADS

MIB = 1024**2
GIB = 1024**3
MAX_WORKERS = 11
RESERVE_BYTES = GIB
OBSERVED_WORKER_PEAK_BYTES = 520 * MIB
PROFILE_BASE_BYTES = 256 * MIB
PROFILE_TRAIN_ROWS = 246


@dataclass(frozen=True)
class WorkerPlan:
    workers: int
    available_bytes: int
    total_bytes: int
    per_worker_budget_bytes: int
    reserve_bytes: int
    max_workers: int
    torch_threads_per_worker: int = CPU_THREADS
    device: str = "cpu"
    dtype: str = "float64"


def estimated_worker_peak(train_rows: int) -> int:
    """Scale the measured dev peak with fold rows, never using returns or model performance."""
    if train_rows <= 0:
        raise ValueError("training row count must be positive")
    variable = OBSERVED_WORKER_PEAK_BYTES - PROFILE_BASE_BYTES
    return (
        PROFILE_BASE_BYTES + (variable * train_rows + PROFILE_TRAIN_ROWS - 1) // PROFILE_TRAIN_ROWS
    )


def choose_workers(
    peak_bytes: int = OBSERVED_WORKER_PEAK_BYTES,
    *,
    max_workers: int = MAX_WORKERS,
    available_bytes: int | None = None,
    total_bytes: int | None = None,
) -> WorkerPlan:
    """Use the largest pool fitting available RAM with 25% per-worker headroom and 1 GiB reserve.

    RAM is sampled immediately before a new pool, independently of market dates and outcomes.
    Fold callers pass a size-scaled estimate and record this complete plan in their manifest.
    """
    if peak_bytes <= 0 or max_workers <= 0:
        raise ValueError("worker peak and maximum must be positive")
    if available_bytes is None or total_bytes is None:
        memory = psutil.virtual_memory()
        available_bytes = int(memory.available) if available_bytes is None else available_bytes
        total_bytes = int(memory.total) if total_bytes is None else total_bytes
    budget = (peak_bytes * 5 + 3) // 4
    capacity = (available_bytes - RESERVE_BYTES) // budget
    if capacity < 1:
        raise MemoryError("available RAM cannot fit one estimated worker plus the system reserve")
    return WorkerPlan(
        workers=min(MAX_WORKERS, max_workers, capacity),
        available_bytes=available_bytes,
        total_bytes=total_bytes,
        per_worker_budget_bytes=budget,
        reserve_bytes=RESERVE_BYTES,
        max_workers=min(MAX_WORKERS, max_workers),
    )
