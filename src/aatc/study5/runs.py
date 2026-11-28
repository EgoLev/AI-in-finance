"""Run factories, prerequisites and registration of the Study 5 runs (PROTOCOL sections 12-13).

Within every plan the units are ordered by fold, so `--first-fold-only` keeps the smallest fold
(1990 for the pre-test, the dry-run fold). Importing this module registers the runs in
`aatc.study5.cli.RUNS`.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from aatc.study5 import provenance
from aatc.study5.cli import RUN_ROOT, register_run
from aatc.study5.config import StudyConfig, load_config, require_frozen
from aatc.study5.runner import RunSpec
from aatc.study5.tasks import (
    ALLOCATOR_TASKS,
    CONFIG_PATH,
    FORECAST_TASK,
    LOCK_PATH,
    PROTOCOL_PATH,
    STATIC_TASK,
    dispatch,
)
from aatc.study5.tuning import ext_units, tuning_units
from aatc.study5.units import Unit, UnitStore

__all__ = [
    "Checked",
    "forecaster_run",
    "learning_curve_run",
    "prerequisites",
    "pretest_run",
    "tuning_ext_run",
    "tuning_run",
    "walkforward_run",
]

LOCK_TOOL = "scripts/study5_lock.py"
VERDICT = "verdict.json"
MIB = 1024 * 1024
LATER_RUNS = ("forecaster", "walkforward", "learning_curve")
ALL_RUNS = ("tuning", "tuning_ext", "controls", "pretest", *LATER_RUNS)


@dataclass(frozen=True)
class Checked:
    """Result of a successful prerequisite check."""

    config: StudyConfig
    lock: dict[str, Any]
    excluded: frozenset[str]


def _lock_tool(base: Path) -> Any:
    """Load the lock script of the checkout (the one the freeze procedure uses)."""
    path = base / LOCK_TOOL
    spec = importlib.util.spec_from_file_location("study5_lock_tool", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verdict(run_root: Path) -> dict[str, bool]:
    """Read the flat controls verdict; absent tasks are excluded."""
    path = run_root / "controls" / VERDICT
    if not path.exists():
        raise RuntimeError(f"controls verdict missing: {path}")
    try:
        entries = json.loads(path.read_bytes())
    except (ValueError, OSError) as error:
        raise RuntimeError(f"invalid controls verdict: {path}") from error
    if not isinstance(entries, dict):
        raise RuntimeError(f"invalid controls verdict: {path}")
    flags: dict[str, bool] = {}
    for task in (*ALLOCATOR_TASKS, FORECAST_TASK):
        entry = entries.get(task)
        if entry is None and task not in entries:
            flags[task] = False
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("passed"), bool):
            raise RuntimeError(f"controls verdict has no pass/fail entry for {task}")
        flags[task] = entry["passed"]
    return flags


def input_hashes(config: StudyConfig, root: str | Path = ".") -> dict[str, str]:
    """Verify and return the same input digests checked by panel.load_inputs."""
    result = {}
    for name in (config.data.industries, config.data.market, config.data.macro):
        path = Path(root) / name
        try:
            expected = json.loads((path.parent / "manifest.json").read_bytes())["files"][path.name][
                "sha256"
            ]
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"missing or invalid input manifest for {path}") from error
        if digest != expected:
            raise ValueError(f"sha256 mismatch: {path.name}")
        result[str(name)] = digest
    return result


def write_pretest_receipt(root: str | Path = ".") -> Path:
    """Evaluate the completed pretest and atomically publish its receipt."""
    from aatc.walkforward import RunStore

    folder = Path(root) / RUN_ROOT / "pretest"
    receipt = importlib.import_module("aatc.study5.evaluate").pretest_check(root)
    receipt["input_hashes"] = input_hashes(load_config(Path(root) / CONFIG_PATH), root)
    store = RunStore(folder, folder / ".staging")
    store.json("receipt.json", receipt)
    return folder / "receipt.json"


def _matching_receipt(
    path: Path,
    lock: dict[str, Any],
    require_pass: bool = False,
    expected_inputs: dict[str, str] | None = None,
) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("config_hash") != lock["config_sha256"]
            or data.get("protocol_hash") != lock["protocol_sha256"]
            or (require_pass and data.get("passed") is not True)
            or (expected_inputs is not None and data.get("input_hashes") != expected_inputs)
        ):
            raise ValueError("failed or hashes differ")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"invalid or missing receipt/meta: {path}: {error}") from error


def _plan_complete(run_dir: Path, units: Iterable[Unit], expected: int) -> bool:
    """Require complete valid units and a completed last session, including after retries."""
    store = UnitStore(run_dir)
    units = list(units)
    if (
        not units
        or not (run_dir / "manifest.json").exists()
        or not all(store.done(u) for u in units)
    ):
        return False
    for unit in units:
        _, meta = store.read(unit)
        if (
            meta.get("eval_missing") != 0
            or meta.get("eval_active_min") != expected
            or meta.get("eval_active_max") != expected
        ):
            return False
    try:
        sessions = list((run_dir / "sessions").glob("*/start.json"))
        if not sessions:
            return False
        last = max(sessions, key=lambda p: json.loads(p.read_bytes())["time"])
        return bool(
            json.loads(last.with_name("end.json").read_bytes()).get("reason") == "completed"
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prerequisites(
    run_name: str, root: str | Path = ".", run_root: str | Path | None = None
) -> Checked:
    """Refuse a run unless its conditions hold (PROTOCOL sections 12-13).

    `tuning` and `tuning_ext` need Freeze A (a verified lock). `controls` needs Freeze B
    because every task uses its frozen Freeze B recipe (D-118). The other runs need Freeze B
    (all eight tuned slots filled, lock kind B) and a controls verdict with a pass/fail entry
    for every task (a stop if both A1 and F1 failed). `forecaster`, `walkforward` and
    `learning_curve` also need a complete, error-free `pretest`.
    """
    if run_name not in ALL_RUNS:
        raise RuntimeError(f"unknown run: {run_name}")
    base = Path(root)
    runs = Path(run_root) if run_root is not None else base / RUN_ROOT
    config = load_config(base / CONFIG_PATH)
    try:
        require_frozen(config)
        tool = _lock_tool(base)
        lock = tool.check_lock(base / PROTOCOL_PATH, base / CONFIG_PATH, base / LOCK_PATH)
    except (ValueError, OSError, KeyError) as error:
        raise RuntimeError(f"{run_name}: the freeze check failed: {error}") from error
    if run_name in ("tuning", "tuning_ext"):
        return Checked(config, lock, frozenset())
    if lock["freeze"] != "B" or not tool.tuned_complete(base / CONFIG_PATH):
        raise RuntimeError(f"{run_name}: Freeze B is required (all eight training.tuned slots)")
    if run_name == "controls":
        return Checked(config, lock, frozenset())
    flags = _verdict(runs)
    _matching_receipt(runs / "controls" / "verdict_meta.json", lock)
    if not flags["A1"] and not flags[FORECAST_TASK]:
        raise RuntimeError(f"{run_name}: controls excluded both A1 and F1 (hard stop S5-1)")
    excluded = frozenset(task for task, passed in flags.items() if not passed)
    if run_name in LATER_RUNS:
        plan = pretest_units(config, excluded)
        if not _plan_complete(runs / "pretest", plan, config.data.industry_count):
            raise RuntimeError(f"{run_name}: pretest is not complete and error-free")
        _matching_receipt(
            runs / "pretest" / "receipt.json",
            lock,
            require_pass=True,
            expected_inputs=input_hashes(config, base),
        )
    return Checked(config, lock, excluded)


# ---------------------------------------------------------------------------------------------
# Plans (pure functions of the configuration)
# ---------------------------------------------------------------------------------------------


def _fold_units(
    years: Iterable[int], tasks: Iterable[str], seeds: Collection[int], excluded: Collection[str]
) -> list[Unit]:
    """Fold-major plan; B2 is deterministic and has the single seed 0."""
    units = []
    for year in years:
        for task in tasks:
            if task in excluded:
                continue
            for seed in (0,) if task == STATIC_TASK else seeds:
                units.append(Unit(task, year, "all", seed))
    return units


def pretest_units(config: StudyConfig, excluded: Collection[str] = ()) -> list[Unit]:
    """Annual refits of A1, A1S, B2, M1-M5b and F1 (ensemble seeds; B2 once)."""
    period = config.split.pretest
    tasks = (*ALLOCATOR_TASKS[:1], STATIC_TASK, *ALLOCATOR_TASKS[1:], FORECAST_TASK)
    years = range(period.first_year, period.last_year + 1)
    return _fold_units(years, tasks, config.training.ensemble_seeds, excluded)


def _test_years(config: StudyConfig) -> range:
    return range(config.split.test.first_year, config.split.test.last_year + 1)


def forecaster_units(config: StudyConfig, excluded: Collection[str] = ()) -> list[Unit]:
    return _fold_units(
        _test_years(config), (FORECAST_TASK,), config.training.ensemble_seeds, excluded
    )


def walkforward_units(config: StudyConfig, excluded: Collection[str] = ()) -> list[Unit]:
    tasks = (*ALLOCATOR_TASKS[:1], STATIC_TASK, *ALLOCATOR_TASKS[1:])
    return _fold_units(_test_years(config), tasks, config.training.ensemble_seeds, excluded)


def learning_curve_units(config: StudyConfig, excluded: Collection[str] = ()) -> list[Unit]:
    curve = config.learning_curve
    return [
        Unit(task, year, str(years), seed)
        for year in _test_years(config)
        for task in ("A1", FORECAST_TASK)
        if task not in excluded
        for years in curve.sizes_years
        for seed in curve.seeds
    ]


def status_units(
    run_name: str, root: str | Path = ".", run_root: str | Path | None = None
) -> list[Unit]:
    """Return expected units for status display without blocking on upstream gates."""
    if run_name not in ALL_RUNS:
        raise RuntimeError(f"unknown run: {run_name}")
    base = Path(root)
    config = load_config(base / CONFIG_PATH)
    if run_name == "tuning":
        return tuning_units(config)
    if run_name == "tuning_ext":
        return ext_units(config)
    if run_name == "controls":
        controls = importlib.import_module("aatc.study5.controls")
        return list(controls.controls_units(config))
    runs_dir = Path(run_root) if run_root is not None else base / RUN_ROOT
    excluded: frozenset[str] = frozenset()
    if (runs_dir / "controls" / VERDICT).exists():
        try:
            flags = _verdict(runs_dir)
        except RuntimeError:
            flags = {}
        excluded = frozenset(task for task, passed in flags.items() if not passed)
    plans = {
        "pretest": pretest_units,
        "forecaster": forecaster_units,
        "walkforward": walkforward_units,
        "learning_curve": learning_curve_units,
    }
    return plans[run_name](config, excluded)


# ---------------------------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------------------------


def _peak_bytes(*, mib: int) -> int:
    return mib * MIB


def _spec(name: str, kind: str, units: list[Unit], checked: Checked, root: str | Path) -> RunSpec:
    if not units:
        raise ValueError(f"{name}: nothing to run")
    config = checked.config
    seeds = sorted({*config.training.tuning_seeds, *config.training.ensemble_seeds})
    return RunSpec(
        name=name,
        units=units,
        function=partial(dispatch, kind=kind, root=str(root)),
        peak_bytes=_peak_bytes(mib=config.runtime.worker_peak_mib),
        max_workers=config.runtime.max_workers,
        config_hash=checked.lock["config_sha256"],
        protocol_hash=checked.lock["protocol_sha256"],
        seeds=seeds,
        input_hashes=input_hashes(config, root),
        lock_hash=provenance.lock_sha256(root),
    )


def tuning_run(root: str | Path = ".") -> RunSpec:
    """Grid on data up to 1989: 8 tasks x grid x tuning seeds (Freeze A suffices)."""
    checked = prerequisites("tuning", root)
    return _spec("tuning", "tuning", tuning_units(checked.config), checked, root)


def tuning_ext_run(root: str | Path = ".") -> RunSpec:
    """Extended tuning trajectories on data up to 1989 (Freeze A suffices)."""
    checked = prerequisites("tuning_ext", root)
    return _spec("tuning_ext", "tuning_ext", ext_units(checked.config), checked, root)


def pretest_run(root: str | Path = ".") -> RunSpec:
    checked = prerequisites("pretest", root)
    units = pretest_units(checked.config, checked.excluded)
    return _spec("pretest", "pretest", units, checked, root)


def forecaster_run(root: str | Path = ".") -> RunSpec:
    checked = prerequisites("forecaster", root)
    units = forecaster_units(checked.config, checked.excluded)
    return _spec("forecaster", "test", units, checked, root)


def walkforward_run(root: str | Path = ".") -> RunSpec:
    checked = prerequisites("walkforward", root)
    units = walkforward_units(checked.config, checked.excluded)
    return _spec("walkforward", "test", units, checked, root)


def learning_curve_run(root: str | Path = ".") -> RunSpec:
    checked = prerequisites("learning_curve", root)
    units = learning_curve_units(checked.config, checked.excluded)
    return _spec("learning_curve", "learning_curve", units, checked, root)


def register_all() -> None:
    """Register the runs; `controls` registers itself on import of its module."""
    importlib.import_module("aatc.study5.controls")  # registers the `controls` run
    register_run("tuning", tuning_run)
    register_run("tuning_ext", tuning_ext_run)
    register_run("pretest", pretest_run)
    register_run("forecaster", forecaster_run)
    register_run("walkforward", walkforward_run)
    register_run("learning_curve", learning_curve_run)


register_all()
