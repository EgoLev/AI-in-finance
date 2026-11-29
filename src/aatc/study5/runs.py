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
from collections.abc import Collection, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from aatc.data.snapshot import file_sha256
from aatc.study5 import provenance
from aatc.study5.cli import RUN_ROOT, register_run
from aatc.study5.config import StudyConfig, load_config, require_frozen
from aatc.study5.family_l import (
    controls_l_run,
    controls_l_units,
    seeds_for_family_l,
    tuning_l_units,
)
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_PROTOCOL_PATH,
    FAMILY_L_TASKS,
    FamilyLConfig,
    combined_lock_sha256,
    family_l_lock_sha256,
    family_l_tuned_complete,
    load_family_l_config,
    require_family_l_frozen,
    verify_family_l_freeze,
)
from aatc.study5.runner import RunSpec, family_l_env_lock_sha256, validate_l_environment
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
    "controls_l_run",
    "forecaster_run",
    "learning_curve_run",
    "prerequisites",
    "pretest_run",
    "tuning_ext_run",
    "tuning_l_run",
    "tuning_run",
    "validate_consumed_runs",
    "walkforward_run",
]

LOCK_TOOL = "scripts/study5_lock.py"
VERDICT = "verdict.json"
MIB = 1024 * 1024
LATER_RUNS = ("forecaster", "walkforward", "learning_curve")
ALL_RUNS = ("tuning", "tuning_ext", "tuning_l", "controls", "controls_l", "pretest", *LATER_RUNS)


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


def _verdict_l(run_root: Path) -> dict[str, bool]:
    """Read the flat controls_l verdict for Family L; absent tasks are excluded."""
    path = run_root / "controls_l" / VERDICT
    if not path.exists():
        raise RuntimeError(f"controls_l verdict missing: {path}")
    try:
        entries = json.loads(path.read_bytes())
    except (ValueError, OSError) as error:
        raise RuntimeError(f"invalid controls_l verdict: {path}") from error
    if not isinstance(entries, dict):
        raise RuntimeError(f"invalid controls_l verdict: {path}")
    flags: dict[str, bool] = {}
    for task in FAMILY_L_TASKS:
        entry = entries.get(task)
        if entry is None and task not in entries:
            flags[task] = False
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("passed"), bool):
            raise RuntimeError(f"controls_l verdict has no pass/fail entry for {task}")
        flags[task] = entry["passed"]
    return flags


def _family_l_present(base: Path) -> bool:
    return (base / FAMILY_L_LOCK_PATH).exists() and (base / FAMILY_L_CONFIG_PATH).exists()


def _combined_lock_hash(base: Path) -> str:
    if not _family_l_present(base):
        return provenance.lock_sha256(base)
    return combined_lock_sha256(base)


def _dual_lock_binding(
    base: Path, core_lock: Mapping[str, Any], l_lock: Mapping[str, Any]
) -> dict[str, str]:
    comb = combined_lock_sha256(base)
    return {
        "combined_lock_sha256": comb,
        "core_config_hash": str(core_lock["config_sha256"]),
        "core_lock_sha256": provenance.lock_sha256(base),
        "core_protocol_hash": str(core_lock["protocol_sha256"]),
        "family_l_config_hash": str(l_lock["config_sha256"]),
        "family_l_lock_sha256": family_l_lock_sha256(base),
        "family_l_protocol_hash": str(l_lock["protocol_sha256"]),
    }


def _controls_l_expected_extra(base: Path, core_lock: dict[str, Any]) -> dict[str, str]:
    return {
        "combined_lock_sha256": combined_lock_sha256(base),
        "core_config_hash": str(core_lock["config_sha256"]),
        "core_lock_sha256": provenance.lock_sha256(base),
        "core_protocol_hash": str(core_lock["protocol_sha256"]),
        "family_l_lock_sha256": family_l_lock_sha256(base),
    }


def validate_pretest_provenance(
    base: Path,
    run_dir: Path,
    units: Iterable[Unit],
    config: StudyConfig,
    lock: dict[str, Any],
    l_lock: dict[str, Any] | None,
) -> dict[str, Any]:
    """Validate manifest bindings before issuing or consuming a pre-test receipt."""
    binding = _run_binding(base, config, lock)
    if l_lock is not None:
        binding.update(_dual_lock_binding(base, lock, l_lock))
        binding["lock_sha256"] = binding["combined_lock_sha256"]
    manifest = _validate_bound_run(base, run_dir, units, binding)
    return _pretest_identity(run_dir, manifest)


def _run_binding(base: Path, config: StudyConfig, lock: Mapping[str, Any]) -> dict[str, Any]:
    """The core bindings shared by the launcher plans."""
    return {
        "config_hash": lock["config_sha256"],
        "scratch": False,
        "protocol_hash": lock["protocol_sha256"],
        "lock_sha256": provenance.lock_sha256(base),
        "input_hashes": input_hashes(config, base),
    }


def _validate_bound_run(
    base: Path,
    run_dir: Path,
    units: Iterable[Unit],
    binding: dict[str, Any],
    *,
    unit_check: provenance.UnitCheck | None = None,
) -> dict[str, Any]:
    manifest = provenance.validate_run(run_dir, units, binding, unit_check=unit_check)
    if "family_l_lock_sha256" in binding:
        try:
            validate_l_environment(manifest, family_l_env_lock_sha256(base))
        except (OSError, ValueError) as error:
            raise provenance.ProvenanceError(f"provenance: {run_dir}: {error}") from error
    return manifest


def _pretest_identity(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "git_sha": manifest["git_sha"],
        "manifest_sha256": file_sha256(run_dir / "manifest.json"),
    }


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
    lock: Mapping[str, Any],
    require_pass: bool = False,
    expected_inputs: dict[str, str] | None = None,
    expected_extra: dict[str, Any] | None = None,
) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("config_hash") != lock["config_sha256"]
            or data.get("protocol_hash") != lock["protocol_sha256"]
            or (require_pass and data.get("passed") is not True)
            or (expected_inputs is not None and data.get("input_hashes") != expected_inputs)
            or (
                expected_extra is not None
                and any(data.get(k) != v for k, v in expected_extra.items())
            )
        ):
            raise ValueError("failed or hashes differ")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError(f"invalid or missing receipt/meta: {path}: {error}") from error


def _require_pretest_receipt(
    run_dir: Path,
    lock: Mapping[str, Any],
    binding: Mapping[str, Any],
    identity: Mapping[str, Any],
) -> None:
    keys = (
        "lock_sha256",
        "combined_lock_sha256",
        "core_lock_sha256",
        "family_l_config_hash",
        "family_l_lock_sha256",
        "family_l_protocol_hash",
    )
    _matching_receipt(
        run_dir / "receipt.json",
        lock,
        require_pass=True,
        expected_inputs=binding["input_hashes"],
        expected_extra={**identity, **{key: binding[key] for key in keys if key in binding}},
    )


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
    return provenance.last_session_completed(run_dir)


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
    if run_name in ("tuning_l", "controls_l"):
        try:
            l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
            require_family_l_frozen(l_cfg)
            l_lock = verify_family_l_freeze(
                base / FAMILY_L_CONFIG_PATH,
                base / FAMILY_L_PROTOCOL_PATH,
                base / FAMILY_L_LOCK_PATH,
            )
        except (ValueError, OSError, KeyError) as error:
            raise RuntimeError(f"{run_name}: Family L freeze check failed: {error}") from error
        if run_name == "controls_l" and (
            l_lock.get("freeze") != "LB" or not family_l_tuned_complete(l_cfg)
        ):
            raise RuntimeError("controls_l: Family L Freeze LB is required (L1, L2, L3 filled)")
        return Checked(config, l_lock, frozenset())
    flags = _verdict(runs)
    _matching_receipt(runs / "controls" / "verdict_meta.json", lock)
    if not flags["A1"] and not flags[FORECAST_TASK]:
        raise RuntimeError(f"{run_name}: controls excluded both A1 and F1 (hard stop S5-1)")
    excluded_core = frozenset(task for task, passed in flags.items() if not passed)
    excluded_l: frozenset[str] = frozenset()
    l_cfg_opt: FamilyLConfig | None = None
    l_lock_opt: dict[str, Any] | None = None
    if _family_l_present(base):
        try:
            l_cfg_opt = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
            require_family_l_frozen(l_cfg_opt)
            l_lock_opt = verify_family_l_freeze(
                base / FAMILY_L_CONFIG_PATH,
                base / FAMILY_L_PROTOCOL_PATH,
                base / FAMILY_L_LOCK_PATH,
            )
        except (ValueError, OSError, KeyError) as error:
            raise RuntimeError(f"{run_name}: Family L freeze check failed: {error}") from error
        if l_lock_opt.get("freeze") != "LB" or not family_l_tuned_complete(l_cfg_opt):
            raise RuntimeError(f"{run_name}: Family L Freeze LB is required (L1, L2, L3 filled)")
        l_flags = _verdict_l(runs)
        _matching_receipt(
            runs / "controls_l" / "verdict_meta.json",
            l_lock_opt,
            expected_extra=_controls_l_expected_extra(base, lock),
        )
        excluded_l = frozenset(task for task, passed in l_flags.items() if not passed)
    excluded = excluded_core | excluded_l
    if run_name in LATER_RUNS:
        plan = pretest_units(config, excluded, l_config=l_cfg_opt)
        if not _plan_complete(runs / "pretest", plan, config.data.industry_count):
            raise RuntimeError(f"{run_name}: pretest is not complete and error-free")
        try:
            identity = validate_pretest_provenance(
                base, runs / "pretest", plan, config, lock, l_lock_opt
            )
        except ValueError as error:
            raise RuntimeError(f"{run_name}: pretest provenance: {error}") from error
        binding: dict[str, Any] = {
            "lock_sha256": _combined_lock_hash(base),
            "input_hashes": input_hashes(config, base),
        }
        if l_lock_opt is not None:
            binding.update(_dual_lock_binding(base, lock, l_lock_opt))
        _require_pretest_receipt(runs / "pretest", lock, binding, identity)
    return Checked(config, lock, excluded)


# ---------------------------------------------------------------------------------------------
# Plans (pure functions of the configuration)
# ---------------------------------------------------------------------------------------------


def _fold_units(
    years: Iterable[int],
    tasks: Iterable[str],
    seeds: Collection[int],
    excluded: Collection[str],
    *,
    l_config: FamilyLConfig | None = None,
) -> list[Unit]:
    """Fold-major plan; B2 and L1 are deterministic with seed 0; L2/L3 use ensemble seeds."""
    units = []
    for year in years:
        for task in tasks:
            if task in excluded:
                continue
            for seed in (0,) if task == STATIC_TASK else seeds:
                units.append(Unit(task, year, "all", seed))
        if l_config is not None:
            for l_task in l_config.tasks:
                if l_task in excluded:
                    continue
                for seed in seeds_for_family_l(l_config, l_task, tuning=False):
                    units.append(Unit(l_task, year, "all", seed))
    return units


def pretest_units(
    config: StudyConfig,
    excluded: Collection[str] = (),
    *,
    l_config: FamilyLConfig | None = None,
) -> list[Unit]:
    """Annual refits of A1, A1S, B2, M1-M5b, F1 and (when supplied) L1-L3."""
    period = config.split.pretest
    tasks = (*ALLOCATOR_TASKS[:1], STATIC_TASK, *ALLOCATOR_TASKS[1:], FORECAST_TASK)
    years = range(period.first_year, period.last_year + 1)
    return _fold_units(years, tasks, config.training.ensemble_seeds, excluded, l_config=l_config)


def _test_years(config: StudyConfig) -> range:
    return range(config.split.test.first_year, config.split.test.last_year + 1)


def forecaster_units(config: StudyConfig, excluded: Collection[str] = ()) -> list[Unit]:
    """Build the list of official test-phase forecaster units."""
    return _fold_units(
        _test_years(config), (FORECAST_TASK,), config.training.ensemble_seeds, excluded
    )


def walkforward_units(
    config: StudyConfig,
    excluded: Collection[str] = (),
    *,
    l_config: FamilyLConfig | None = None,
) -> list[Unit]:
    """Build the list of official test-phase walk-forward allocator units."""
    tasks = (*ALLOCATOR_TASKS[:1], STATIC_TASK, *ALLOCATOR_TASKS[1:])
    return _fold_units(
        _test_years(config), tasks, config.training.ensemble_seeds, excluded, l_config=l_config
    )


def learning_curve_units(config: StudyConfig, excluded: Collection[str] = ()) -> list[Unit]:
    """Build the list of official test-phase learning-curve units."""
    curve = config.learning_curve
    return [
        Unit(task, year, str(years), seed)
        for year in _test_years(config)
        for task in ("A1", FORECAST_TASK)
        if task not in excluded
        for years in curve.sizes_years
        for seed in curve.seeds
    ]


def validate_consumed_runs(
    base: Path,
    run_root: Path,
    phase: str,
    config: StudyConfig,
    lock: Mapping[str, Any],
    excluded: Collection[str],
    *,
    l_config: FamilyLConfig | None = None,
    l_lock: Mapping[str, Any] | None = None,
    unit_check: provenance.UnitCheck | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate the official forecast, allocation and learning-curve inputs for evaluation."""
    if phase not in ("test", "pretest"):
        raise ValueError(f"unknown evaluation phase: {phase}")
    if (l_config is None) != (l_lock is None):
        raise ValueError("evaluation requires both the Family L config and lock")
    core = _run_binding(base, config, lock)
    dual = core
    if l_lock is not None:
        extra = _dual_lock_binding(base, lock, l_lock)
        dual = {**core, **extra, "lock_sha256": extra["combined_lock_sha256"]}
    plans = {"pretest": (pretest_units(config, excluded, l_config=l_config), dual)}
    if phase == "test":
        plans.update(
            walkforward=(walkforward_units(config, excluded, l_config=l_config), dual),
            forecaster=(forecaster_units(config, excluded), core),
            learning_curve=(learning_curve_units(config, excluded), core),
        )
    manifests = {}
    for name, (units, binding) in plans.items():
        folder = run_root / name
        # The launcher does not create a run for an empty plan, e.g. an excluded F1.
        if not units:
            if name == "pretest":
                raise provenance.ProvenanceError(f"provenance: {folder}: empty pretest plan")
            continue
        manifest = _validate_bound_run(base, folder, units, binding, unit_check=unit_check)
        _require_completion(folder, manifest, len(units))
        manifests[name] = manifest
    if phase == "test":
        folder = run_root / "pretest"
        try:
            _require_pretest_receipt(
                folder, lock, dual, _pretest_identity(folder, manifests["pretest"])
            )
        except (OSError, RuntimeError) as error:
            raise provenance.ProvenanceError(f"provenance: {folder}: {error}") from error
    return manifests


def _require_completion(run_dir: Path, manifest: Mapping[str, Any], planned: int) -> None:
    """A launcher completion attests the run stamp after its last session succeeds."""
    try:
        # The launcher writes the record only on success and omits a separate pass flag.
        completion = json.loads((run_dir / "completion.json").read_bytes())
        if (
            not isinstance(completion, dict)
            or completion.get("passed", True) is not True
            or completion.get("dirty") is not False
            or completion.get("git_sha") != manifest["git_sha"]
            or completion.get("lock_sha256") != manifest["lock_sha256"]
            or type(completion.get("total_units")) is not int
            or completion["total_units"] < planned
        ):
            raise ValueError(
                "completion.json does not attest a completed run with matching provenance"
            )
        if not provenance.last_session_completed(run_dir):
            raise ValueError("last session did not complete")
    except (OSError, ValueError) as error:
        raise provenance.ProvenanceError(f"provenance: {run_dir}: {error}") from error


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
    if run_name == "tuning_l":
        return tuning_l_units(load_family_l_config(base / FAMILY_L_CONFIG_PATH), config)
    if run_name == "controls":
        controls = importlib.import_module("aatc.study5.controls")
        return list(controls.controls_units(config))
    if run_name == "controls_l":
        return controls_l_units(config, load_family_l_config(base / FAMILY_L_CONFIG_PATH))
    runs_dir = Path(run_root) if run_root is not None else base / RUN_ROOT
    excluded_set: set[str] = set()
    if (runs_dir / "controls" / VERDICT).exists():
        with suppress(RuntimeError):
            excluded_set.update(task for task, ok in _verdict(runs_dir).items() if not ok)
    l_cfg_opt: FamilyLConfig | None = None
    if _family_l_present(base):
        l_cfg_opt = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
        if (runs_dir / "controls_l" / VERDICT).exists():
            with suppress(RuntimeError):
                excluded_set.update(task for task, ok in _verdict_l(runs_dir).items() if not ok)
    excluded = frozenset(excluded_set)
    if run_name == "pretest":
        return pretest_units(config, excluded, l_config=l_cfg_opt)
    if run_name == "walkforward":
        return walkforward_units(config, excluded, l_config=l_cfg_opt)
    if run_name == "forecaster":
        return forecaster_units(config, excluded)
    return learning_curve_units(config, excluded)


# ---------------------------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------------------------


def _peak_bytes(*, mib: int) -> int:
    return mib * MIB


def _spec(
    name: str,
    kind: str,
    units: list[Unit],
    checked: Checked,
    root: str | Path,
    *,
    lock_hash: str | None = None,
    extra_binding: dict[str, Any] | None = None,
) -> RunSpec:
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
        lock_hash=lock_hash if lock_hash is not None else provenance.lock_sha256(root),
        extra_binding=dict(extra_binding) if extra_binding is not None else {},
        env_lock_sha256=family_l_env_lock_sha256(root),
    )


def tuning_run(root: str | Path = ".") -> RunSpec:
    """Grid on data up to 1989: 8 tasks x grid x tuning seeds (Freeze A suffices)."""
    checked = prerequisites("tuning", root)
    return _spec("tuning", "tuning", tuning_units(checked.config), checked, root)


def tuning_ext_run(root: str | Path = ".") -> RunSpec:
    """Extended tuning trajectories on data up to 1989 (Freeze A suffices)."""
    checked = prerequisites("tuning_ext", root)
    return _spec("tuning_ext", "tuning_ext", ext_units(checked.config), checked, root)


def tuning_l_run(root: str | Path = ".") -> RunSpec:
    """Family L grid on data up to 1989: 59 units (core Freeze B + Family L Freeze L-A)."""
    base = Path(root)
    checked = prerequisites("tuning_l", base)
    core_lock = _lock_tool(base).check_lock(
        base / PROTOCOL_PATH, base / CONFIG_PATH, base / LOCK_PATH
    )
    l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
    return _spec(
        "tuning_l",
        "tuning_l",
        tuning_l_units(l_cfg, checked.config),
        checked,
        base,
        lock_hash=_combined_lock_hash(base),
        extra_binding=_dual_lock_binding(base, core_lock, checked.lock),
    )


def pretest_run(root: str | Path = ".") -> RunSpec:
    """Construct the RunSpec for the 1990-1999 pre-test run."""
    base = Path(root)
    checked = prerequisites("pretest", base)
    l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH) if _family_l_present(base) else None
    extra = (
        _dual_lock_binding(
            base,
            checked.lock,
            verify_family_l_freeze(
                base / FAMILY_L_CONFIG_PATH,
                base / FAMILY_L_PROTOCOL_PATH,
                base / FAMILY_L_LOCK_PATH,
            ),
        )
        if _family_l_present(base)
        else {}
    )
    units = pretest_units(checked.config, checked.excluded, l_config=l_cfg)
    return _spec(
        "pretest",
        "pretest",
        units,
        checked,
        base,
        lock_hash=_combined_lock_hash(base),
        extra_binding=extra,
    )


def forecaster_run(root: str | Path = ".") -> RunSpec:
    """Construct the RunSpec for the 2000-2025 forecaster run."""
    checked = prerequisites("forecaster", root)
    units = forecaster_units(checked.config, checked.excluded)
    return _spec("forecaster", "test", units, checked, root)


def walkforward_run(root: str | Path = ".") -> RunSpec:
    """Construct the RunSpec for the 2000-2025 walk-forward run."""
    base = Path(root)
    checked = prerequisites("walkforward", base)
    l_cfg = load_family_l_config(base / FAMILY_L_CONFIG_PATH) if _family_l_present(base) else None
    extra = (
        _dual_lock_binding(
            base,
            checked.lock,
            verify_family_l_freeze(
                base / FAMILY_L_CONFIG_PATH,
                base / FAMILY_L_PROTOCOL_PATH,
                base / FAMILY_L_LOCK_PATH,
            ),
        )
        if _family_l_present(base)
        else {}
    )
    units = walkforward_units(checked.config, checked.excluded, l_config=l_cfg)
    return _spec(
        "walkforward",
        "test",
        units,
        checked,
        base,
        lock_hash=_combined_lock_hash(base),
        extra_binding=extra,
    )


def learning_curve_run(root: str | Path = ".") -> RunSpec:
    """Construct the RunSpec for the 2000-2025 learning-curve run."""
    checked = prerequisites("learning_curve", root)
    units = learning_curve_units(checked.config, checked.excluded)
    return _spec("learning_curve", "learning_curve", units, checked, root)


def register_all() -> None:
    """Register the runs; `controls` registers itself on import of its module."""
    importlib.import_module("aatc.study5.controls")  # registers the `controls` run
    register_run("tuning", tuning_run)
    register_run("tuning_ext", tuning_ext_run)
    register_run("tuning_l", tuning_l_run)
    register_run("controls_l", controls_l_run)
    register_run("pretest", pretest_run)
    register_run("forecaster", forecaster_run)
    register_run("walkforward", walkforward_run)
    register_run("learning_curve", learning_curve_run)


register_all()
