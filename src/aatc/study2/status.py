"""Read-only session/process progress; no training data, decoder or fitting dependency."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil


def describe(folder: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report recorded session times as lower bounds when an interrupted session lost its end."""
    active = False
    active_processes: dict[int, float] = {}
    owner_path = folder / "owner.json"
    if owner_path.exists():
        owner = json.loads(owner_path.read_text("utf-8"))
        try:
            process = psutil.Process(owner["pid"])
            active = (
                owner["host"] == platform.node()
                and owner["state"] == "running"
                and process.create_time() == owner["create_time"]
                and process.is_running()
            )
            if active:
                active_processes = {
                    p.pid: p.create_time() for p in process.children(recursive=True)
                }
        except (psutil.Error, KeyError):
            active = False
    elapsed, lower_bound, sessions = 0.0, False, []
    for path in sorted((folder / "sessions").glob("*/start.json")):
        start = json.loads(path.read_text("utf-8"))
        ending = path.parent / "end.json"
        end = json.loads(ending.read_text("utf-8")) if ending.exists() else None
        if end is not None:
            elapsed += end["wall_seconds"]
            lower_bound |= end.get("elapsed_is_lower_bound", False)
        elif (
            active
            and start.get("pid") in active_processes
            and datetime.fromisoformat(start["start_utc"]).timestamp()
            >= active_processes[start["pid"]]
        ):
            elapsed += (
                datetime.now(UTC) - datetime.fromisoformat(start["start_utc"])
            ).total_seconds()
        else:
            lower_bound = True
        sessions.append(dict(start=start, end=end))
    folds: dict[str, int] = {}
    for row in rows:
        if "year" in row["unit"] and not row["unit"].get("reference"):
            key = str(row["unit"]["year"])
            folds[key] = folds.get(key, 0) + 1
    progress = folder / "progress.log"
    last = json.loads(progress.read_text("utf-8").splitlines()[-1]) if progress.exists() else {}
    return dict(
        active=active,
        completed_by_fold=folds,
        elapsed_wall_seconds=elapsed,
        elapsed_is_lower_bound=lower_bound,
        sessions=sessions,
        latest_workers=last.get("workers"),
        latest_peak_bytes=last.get("peak_bytes"),
        latest_available_bytes=last.get("available_bytes"),
    )
