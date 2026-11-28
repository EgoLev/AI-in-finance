"""Write the Study 5 evaluation tables (UTF-8, LF; CSV for tables, JSON for documents).

`run_evaluation` is the callable the command line wires up; it reads finished runs and
never trains. Nothing is written unless a caller passes (or accepts) an output folder.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aatc.study5.config import load_config, require_frozen, verify_freeze
from aatc.study5.evaluate import evaluate_all, run_etf_continuity
from aatc.study5.panel import build_panel
from aatc.study5.tasks import ALLOCATOR_TASKS, FORECAST_TASK

RUN_ROOT = Path("results/study5/runs")
FINAL_DIRS = {"test": Path("results/study5/final"), "pretest": Path("results/study5/final_pretest")}


def _plain(value: Any) -> Any:
    """Convert numpy scalars, tuples and non-finite floats to strict JSON values."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        items = sorted(value) if isinstance(value, set | frozenset) else value
        return [_plain(v) for v in items]
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _is_table(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(row, Mapping) for row in value)


def _write_json(path: Path, document: Any) -> None:
    text = json.dumps(_plain(document), indent=2, sort_keys=True, allow_nan=False) + "\n"
    _atomic_write(path, lambda handle: handle.write(text))


def _write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    frame = pd.DataFrame([_plain(row) for row in rows])
    _atomic_write(path, lambda handle: frame.to_csv(handle, index=False, lineterminator="\n"))


def _atomic_write(path: Path, write: Any) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            write(handle)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _emit(out: Path, name: str, value: Any, written: list[str]) -> None:
    """A table becomes `name.csv`; a dict becomes `name.json` with its tables split off."""
    if _is_table(value):
        _write_csv(out / f"{name}.csv", value)
        written.append(f"{name}.csv")
    elif isinstance(value, Mapping):
        rest: dict[str, Any] = {}
        for key, item in value.items():
            if _is_table(item):
                _emit(out, f"{name}_{key}", item, written)
            else:
                rest[str(key)] = item
        if rest:
            _write_json(out / f"{name}.json", rest)
            written.append(f"{name}.json")


def summary_of(results: Mapping[str, Any]) -> dict[str, Any]:
    """Primary and secondary inference, family M decisions, and the hard-stop status."""
    stops = results["hard_stops"]
    return {
        "phase": results["phase"],
        "years": results["years"],
        "excluded": results["excluded"],
        "primary": results["primary_holm"],
        "secondary": {key: results["secondary"][key] for key in ("HS1", "HS2")},
        "family_m": results["family_m"]["holm"],
        "h4": {key: results["h4"].get(key) for key in ("statistic", "p", "positive")},
        "hard_stops": {
            "s5_2_ok": stops["s5_2"]["ok"],
            "s5_2_violations": stops["s5_2"]["violations"],
            "s5_4_ok": stops["s5_4"]["ok"],
        },
    }


def write_tables(results: Mapping[str, Any], out_dir: str | Path = FINAL_DIRS["test"]) -> list[str]:
    """Write one table or document per result plus `summary.json`; returns the file names."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "tables_manifest.json"
    if manifest.exists():
        for name in json.loads(manifest.read_text(encoding="utf-8")):
            if isinstance(name, str) and Path(name).name == name:
                (out / name).unlink(missing_ok=True)
        manifest.unlink()
    stops = results["hard_stops"]
    if not stops["s5_2"]["ok"] or not stops["s5_4"]["ok"]:
        _write_json(out / "hard_stop.json", {"blocked": True, "hard_stops": stops})
        raise RuntimeError("Study 5 evaluation blocked by hard stop; audit hard_stop.json")
    (out / "hard_stop.json").unlink(missing_ok=True)
    written: list[str] = []
    for name in sorted(results):
        value = results[name]
        if isinstance(value, Mapping | list) and not (isinstance(value, list) and not value):
            _emit(out, name, value, written)
    _write_json(out / "summary.json", summary_of(results))
    written.append("summary.json")
    _write_json(manifest, sorted(written))
    return sorted(written)


def load_excluded(run_root: str | Path, lock: Mapping[str, Any] | None = None) -> frozenset[str]:
    """Models excluded by the flat controls verdict, including missing tasks."""
    path = Path(run_root) / "controls" / "verdict.json"
    if not path.exists():
        raise FileNotFoundError(f"controls verdict missing: {path}")
    if lock is None:
        base = Path(run_root).parents[2]
        lock = verify_freeze(
            base / "configs/study5.yaml",
            base / "docs/study5/PROTOCOL.md",
            base / "configs/study5.lock",
        )
    meta_path = path.with_name("verdict_meta.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"missing or invalid controls verdict metadata: {meta_path}") from error
    if not isinstance(meta, dict) or any(
        meta.get(key) != lock[lock_key]
        for key, lock_key in (
            ("config_hash", "config_sha256"),
            ("protocol_hash", "protocol_sha256"),
        )
    ):
        raise ValueError("controls verdict metadata hashes differ from current lock")
    verdict = json.loads(path.read_text(encoding="utf-8"))
    return frozenset(
        task
        for task in (*ALLOCATOR_TASKS, FORECAST_TASK)
        if verdict.get(task, {}).get("passed") is not True
    )


def run_evaluation(
    root: str | Path,
    out_dir: str | Path | None = None,
    *,
    phase: str = "test",
    excluded: Collection[str] | None = None,
) -> dict[str, Any]:
    """Verify the freeze, rebuild the panel, evaluate the finished runs and write the tables.

    `root` is the repository root. `out_dir` defaults to `results/study5/final` (test) or
    `results/study5/final_pretest` (pretest) under `root`. Without `excluded` the controls
    verdict file is required.
    """
    base = Path(root)
    config_path = base / "configs" / "study5.yaml"
    lock = verify_freeze(
        config_path, base / "docs" / "study5" / "PROTOCOL.md", base / "configs" / "study5.lock"
    )
    config = load_config(config_path)
    require_frozen(config)
    panel = build_panel(config, base, phase=phase)  # type: ignore[arg-type]
    runs = base / RUN_ROOT
    skipped = load_excluded(runs, lock) if excluded is None else frozenset(excluded)
    tuning = runs / "tuning"
    results = evaluate_all(
        config,
        panel,
        runs,
        phase=phase,
        excluded=skipped,
        tuning_dir=tuning if tuning.exists() else None,
    )
    if (
        phase == "test"
        and "A1" not in skipped
        and results["hard_stops"]["s5_2"]["ok"]
        and results["hard_stops"]["s5_4"]["ok"]
    ):
        results["etf_continuity"] = run_etf_continuity(base, config, panel)
    target = base / FINAL_DIRS[phase] if out_dir is None else Path(out_dir)
    write_tables(results, target)
    return results
