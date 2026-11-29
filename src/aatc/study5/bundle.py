"""Lossless Study 5 evaluation inputs and their provenance, independent of raw runs."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from aatc.data.snapshot import file_sha256
from aatc.study5 import provenance, runs
from aatc.study5.family_l import encode_l_size, frozen_l_recipe, seeds_for_family_l
from aatc.study5.panel import build_panel
from aatc.study5.tasks import FORECAST_TASK, TUNED_TASKS
from aatc.study5.units import Unit, UnitStore

if TYPE_CHECKING:
    from aatc.study5.config import StudyConfig
    from aatc.study5.evaluate import TaskOutputs
    from aatc.study5.family_l_config import FamilyLConfig
    from aatc.study5.panel import Panel

DEFAULT_BUNDLE = Path("results/study5/bundle")
SCHEMA = "study5-bundle-1"
MANIFEST = "bundle_manifest.json"
OUTPUT_RUNS = ("pretest", "walkforward", "forecaster", "learning_curve")
CORE_TUNING_RUNS = ("tuning", "tuning_ext")
OPTIONAL_ARRAYS = ("weights", "h_net", "h_har", "prob")
STAMP = tuple[str, str]
# The historical Freeze A lock recorded by tuning_ext units (9802723:configs/study5.lock).
TUNING_EXT_FREEZE_A = "1d3fc0a62199954e79c78e15dea1d0851fd10997f86bf1cc15f8487f03421ead"

_README = """# Study 5 evaluation bundle

Run these commands from the repository root. First create the pinned environment (Python
3.12.14): `uv python install 3.12.14`, then
`uv sync --project environments/study5-family-l --locked --python 3.12.14`.

Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"
$py = ".\\environments\\study5-family-l\\.venv\\Scripts\\python.exe"
& $py -m aatc.study5 bundle-verify --bundle results/study5/bundle
& $py -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
& $py -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

macOS / Linux (bash):

```bash
export PYTHONPATH=src
PY=./environments/study5-family-l/.venv/bin/python
"$PY" -m aatc.study5 bundle-verify --bundle results/study5/bundle
"$PY" -m aatc.study5 bundle-evaluate --phase test --out .pytest_tmp/bundle-test
"$PY" -m aatc.study5 bundle-evaluate --phase pretest --out .pytest_tmp/bundle-pretest
```

`bundle-export --out results/study5/bundle` (same interpreter and `PYTHONPATH`) regenerates the
bundle. Export requires the original completed runs. Verify and evaluate work in a clean clone using
the bundle, committed locks, and committed inputs under `data/study2/french`,
`data/study4/macro`, and `data/snapshot`. Evaluation reproduces `results/study5/final/` and
`results/study5/final_pretest/`, including their table manifests.

The bundle holds ensembled fold outputs, weekly per-seed diagnostics for the full-history
allocation arms at the registered 5 bp cost, A1 network states used by the ETF continuity
check, selected development tuning values, and provenance for the original runs. Family L
tuning recorded validation values only. The early core tuning runs predate completion
records and some provenance stamps. Their last sessions attest completion and their config
and protocol hashes match the committed freeze history. The unit index preserves the
original stamps, including absent fields, and hashes the original unit files.

Numeric archives use lossless float64 and int64 arrays. Keys are sorted before writing
with NumPy's compressed ZIP writer, which supplies a fixed ZIP entry date. Indexes use
sorted JSON keys and LF line endings. Copied run records retain their original bytes.
Exports from the same checkout and runs are byte-identical with the pinned environment.

The bundle cannot resume training, recover individual seed weights, reconstruct full
tuning grids, or rerun controls. Original unit files are needed to verify the unit hashes
against their payloads.
"""


@dataclass(frozen=True)
class TuningValues:
    """The saved development values at one frozen recipe, in seed order."""

    run: str
    size: str
    seeds: tuple[int, ...]
    validation: tuple[float, ...]
    train_value: tuple[float, ...] | None
    epochs: int | None

    def gap(self) -> dict[str, float]:
        if self.train_value is None or self.epochs is None:
            raise ValueError("tuning gap requires matching training values and epochs")
        val, train = np.mean(self.validation), np.mean(self.train_value)
        return {
            "epochs": float(self.epochs),
            "validation": float(val),
            "train": float(train),
            "gap": float(val - train),
        }


class RunSource(Protocol):
    """Read task outputs, network states, tuning values and verbatim run records."""

    @property
    def run_root(self) -> Path:
        """Root of run manifests, sessions, completions, verdicts and the pretest receipt."""
        ...

    def task(
        self,
        run: str,
        task: str,
        years: Sequence[int],
        seeds: Sequence[int],
        size: str = "all",
        *,
        expected_stamp: STAMP | None = None,
    ) -> TaskOutputs: ...

    def a1_state(
        self, run: str, year: int, seed: int, *, expected_stamp: STAMP | None = None
    ) -> dict[str, NDArray[Any]]: ...

    def tuning_values(
        self, config: StudyConfig, directory: Path, task: str
    ) -> TuningValues | None: ...


class DirectorySource:
    """Read the original immutable run files using the evaluator's ensemble logic."""

    def __init__(self, run_root: str | Path) -> None:
        self.run_root = Path(run_root)

    def task(
        self,
        run: str,
        task: str,
        years: Sequence[int],
        seeds: Sequence[int],
        size: str = "all",
        *,
        expected_stamp: STAMP | None = None,
    ) -> TaskOutputs:
        from aatc.study5.evaluate import load_task

        return load_task(
            self.run_root / run, task, years, seeds, size, expected_stamp=expected_stamp
        )

    def a1_state(
        self, run: str, year: int, seed: int, *, expected_stamp: STAMP | None = None
    ) -> dict[str, NDArray[Any]]:
        unit = Unit("A1", year, "all", seed)
        directory = self.run_root / run
        arrays, meta = UnitStore(directory).read(unit)
        if expected_stamp is not None:
            provenance.check_unit_stamp(directory, unit, meta, expected_stamp)
        return {key: value for key, value in arrays.items() if key.startswith("state__")}

    def tuning_values(self, config: StudyConfig, directory: Path, task: str) -> TuningValues | None:
        from aatc.study5.evaluate import read_tuning_values

        return read_tuning_values(config, directory, task)


def _json_bytes(document: Any) -> bytes:
    return (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return document


def _write_json(path: Path, document: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_json_bytes(document))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha(value: object, length: int = 64) -> bool:
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _inventory(directory: Path) -> dict[str, dict[str, int | str]]:
    files: dict[str, dict[str, int | str]] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"bundle contains a symbolic link: {path}")
        if path.is_file() and path != directory / MANIFEST:
            files[path.relative_to(directory).as_posix()] = {
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
            }
    return files


def _total(files: Mapping[str, Mapping[str, str | int]]) -> int:
    return sum(int(info["bytes"]) for info in files.values())


def _save_arrays(path: Path, arrays: Mapping[str, NDArray[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **dict(sorted(arrays.items())))  # type: ignore[arg-type]


def _read_arrays(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _output_path(run: str, task: str, size: str) -> str:
    return f"outputs/{run}/{task}__{size}.npz"


def _state_path(year: int, seed: int) -> str:
    return f"etf/A1_states__{year}_s{seed}.npz"


def _seed_path(run: str, task: str) -> str:
    return f"seeds/{run}/{task}.npz"


class BundleSource:
    """Read a hashed bundle. Registered evaluation also checks its provenance bindings."""

    def __init__(self, bundle_dir: str | Path, *, root: str | Path = ".") -> None:
        self.bundle_dir = Path(bundle_dir)
        self.root = Path(root)
        self.run_root = self.bundle_dir / "runs"
        self.manifest = _read_json(self.bundle_dir / MANIFEST)
        payload = {k: v for k, v in self.manifest.items() if k != "manifest_sha256"}
        if (
            payload.get("schema") != SCHEMA
            or self.manifest.get("manifest_sha256") != _digest(_json_bytes(payload))
            or not _is_sha(payload.get("repository_git_sha"), 40)
        ):
            raise ValueError("invalid bundle manifest or manifest checksum")
        files = _inventory(self.bundle_dir)
        if files != payload.get("files"):
            expected = payload.get("files", {})
            errors = sorted(
                name
                for name in set(files) | set(expected)
                if (files.get(name) != expected.get(name))
            )
            raise ValueError(f"bundle file hash, size or inventory mismatch: {', '.join(errors)}")
        if (
            payload.get("total_bytes")
            != _total(files) + (self.bundle_dir / MANIFEST).stat().st_size
        ):
            raise ValueError("bundle total bytes mismatch")

    def _check_stamp(self, run: str, expected: STAMP | None) -> None:
        if expected is not None:
            data = self.manifest["sources"][run]
            if (data["git_sha"], data["lock_sha256"]) != expected:
                raise provenance.ProvenanceError(f"{run}: bundle provenance stamp mismatch")

    def task(
        self,
        run: str,
        task: str,
        years: Sequence[int],
        seeds: Sequence[int],
        size: str = "all",
        *,
        expected_stamp: STAMP | None = None,
    ) -> TaskOutputs:
        from aatc.study5.evaluate import TaskOutputs

        self._check_stamp(run, expected_stamp)
        arrays = _read_arrays(self.bundle_dir / _output_path(run, task, size))
        used_years = tuple(int(year) for year in arrays["years"])
        used_seeds = tuple(int(seed) for seed in arrays["seeds"])
        wanted_seeds = (0,) if task == "B2" else tuple(sorted(set(map(int, seeds))))
        if used_years != tuple(sorted(set(map(int, years)))) or used_seeds != wanted_seeds:
            raise ValueError(f"{run}/{task}__{size}: bundle fold or seed set mismatch")
        return TaskOutputs(
            task,
            used_years,
            used_seeds,
            arrays["rows"],
            arrays["fold_year"],
            arrays.get("weights"),
            arrays.get("h_net"),
            arrays.get("h_har"),
            arrays.get("prob"),
            dict(
                zip(map(int, arrays["train_year"]), map(float, arrays["train_value"]), strict=True)
            ),
        )

    def a1_state(
        self, run: str, year: int, seed: int, *, expected_stamp: STAMP | None = None
    ) -> dict[str, NDArray[Any]]:
        if run != "walkforward":
            raise ValueError("the bundle only contains test-fold A1 network states")
        self._check_stamp(run, expected_stamp)
        return _read_arrays(self.bundle_dir / _state_path(year, seed))

    def tuning_values(self, config: StudyConfig, directory: Path, task: str) -> TuningValues | None:
        subset = _read_json(self.bundle_dir / "tuning/tuning_subset.json")
        record = subset["selected"].get(task)
        if record is None:
            return None
        return TuningValues(
            record["run"],
            record["size"],
            tuple(record["seeds"]),
            tuple(record["validation"]),
            tuple(record["train_value"]) if record["train_value"] is not None else None,
            record["epochs"],
        )

    def seed_series(self, run: str, outputs: TaskOutputs) -> dict[str, NDArray[np.float64]]:
        """Read the continuous 5 bp weekly diagnostics in task seed and row order."""
        series = _read_arrays(self.bundle_dir / _seed_path(run, outputs.task))
        keys = {"net_return", "turnover", "max_weight", "top3_weight", "effective_n"}
        shape = (len(outputs.seeds), len(outputs.rows))
        if series.keys() != keys or any(
            values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all()
            for values in series.values()
        ):
            raise ValueError(f"{run}/{outputs.task}: invalid seed diagnostics")
        return series

    def _check_units(
        self, directory: Path, units: Iterable[Unit], stamp: tuple[str | None, str | None]
    ) -> None:
        index = _read_json(directory / "units_index.json")
        expected = {unit.unit_id: unit for unit in units}
        if set(index) != set(expected):
            raise ValueError(f"{directory}: bundle unit index differs from plan")
        for key, unit in expected.items():
            meta = index[key]
            provenance.check_unit_stamp(directory, unit, meta, stamp)
            if not _is_sha(meta.get("sha256")) or not {"git_sha", "lock_sha256"} <= meta.keys():
                raise ValueError(f"{directory}: invalid indexed provenance for {key}")

    def validate(
        self,
        base: Path,
        phase: str,
        config: StudyConfig,
        lock: dict[str, Any],
        excluded: Collection[str],
        l_config: FamilyLConfig | None,
        l_lock: dict[str, Any] | None,
    ) -> dict[str, dict[str, Any]]:
        """Validate the inventory and both phases' attestations before registered evaluation."""
        from aatc.study5 import tables

        if phase not in ("test", "pretest"):
            raise ValueError(f"unknown evaluation phase: {phase}")
        if self.manifest["locks"] != tables.evaluation_locks(base, family_l=l_lock is not None):
            raise ValueError("bundle lock hashes differ from the committed locks")
        if excluded != tables.load_excluded(self.run_root, lock, l_lock=l_lock, root=base):
            raise ValueError("bundle exclusions differ from the control verdicts")
        plans = _plans(config, excluded, l_config)
        names = sorted(plans)
        folders = sorted(path.name for path in self.run_root.iterdir() if path.is_dir())
        if self.manifest["runs"] != names or folders != names:
            raise ValueError("bundle covered runs differ from the registered plans")
        if self.manifest["sources"] != _sources(self.run_root, plans):
            raise ValueError("bundle source summaries differ from copied run records")
        manifests = runs.validate_consumed_runs(
            base,
            self.run_root,
            "test",
            config,
            lock,
            excluded,
            l_config=l_config,
            l_lock=l_lock,
            unit_check=self._check_units,
        )
        _validate_supporting_runs(
            base, self.run_root, plans, config, lock, l_lock, self._check_units
        )
        _check_payloads(self, plans, config, excluded, l_config)
        return manifests if phase == "test" else {"pretest": manifests["pretest"]}


def _plans(
    config: StudyConfig,
    excluded: Collection[str],
    l_config: FamilyLConfig | None,
) -> dict[str, list[Unit]]:
    from aatc.study5.controls import controls_units
    from aatc.study5.family_l import controls_l_units, tuning_l_units
    from aatc.study5.tuning import ext_units, tuning_units

    plans = {
        "pretest": runs.pretest_units(config, excluded, l_config=l_config),
        "walkforward": runs.walkforward_units(config, excluded, l_config=l_config),
        "forecaster": runs.forecaster_units(config, excluded),
        "learning_curve": runs.learning_curve_units(config, excluded),
        "controls": controls_units(config),
        "tuning": tuning_units(config),
        "tuning_ext": ext_units(config),
    }
    if l_config is not None:
        plans["controls_l"] = controls_l_units(config, l_config)
        plans["tuning_l"] = tuning_l_units(l_config, config)
    return {name: plan for name, plan in plans.items() if plan}


def _sources(run_root: Path, plans: Mapping[str, Sequence[Unit]]) -> dict[str, Any]:
    from aatc.study5.tables import _source

    return {name: _source(run_root / name) for name in sorted(plans)}


def _historical_binding(
    name: str,
    manifest: Mapping[str, Any],
    lock: dict[str, Any],
    l_lock: dict[str, Any] | None,
    core: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str | None, str | None] | None]:
    if name in CORE_TUNING_RUNS and manifest.get("lock_sha256") is None:
        history = lock.get("amendments", [])
        # Basic tuning predates unit stamping. The extension has a stamped historical lock.
        entry = history[0 if name == "tuning" else 3] if len(history) > 3 else {}
        if not entry:
            raise ValueError(f"{name}: missing historical Freeze A binding")
        binding = {
            "config_hash": entry["config_sha256"],
            "protocol_hash": entry["protocol_sha256"],
            "input_hashes": core["input_hashes"],
            "lock_sha256": None,
        }
        stamp = (None, None) if name == "tuning" else (manifest["git_sha"], TUNING_EXT_FREEZE_A)
        return binding, stamp
    if name == "tuning_l" and l_lock is not None:
        previous = l_lock.get("amendments", [])
        if previous and manifest.get("config_hash") == previous[-1]["config_sha256"]:
            old = previous[-1]
            # Freeze L-B preserves the last L-A record and prior amendments.
            l_hash = _digest(
                _json_bytes(
                    {
                        **old,
                        "amendments": previous[:-1],
                        "freeze_la": {
                            key: old[key]
                            for key in ("config_without_tuned_sha256", "protocol_sha256")
                        },
                    }
                )
            )
            combined = _digest(f"{core['lock_sha256']}:{l_hash}".encode("ascii"))
            return {
                **core,
                "config_hash": old["config_sha256"],
                "protocol_hash": old["protocol_sha256"],
                "lock_sha256": combined,
                "combined_lock_sha256": combined,
                "core_config_hash": core["config_hash"],
                "core_protocol_hash": core["protocol_hash"],
                "core_lock_sha256": core["lock_sha256"],
                "family_l_lock_sha256": l_hash,
                "family_l_config_hash": old["config_sha256"],
                "family_l_protocol_hash": old["protocol_sha256"],
            }, None
    raise ValueError(f"{name}: unrecognized historical lock binding")


def _validate_supporting_runs(
    base: Path,
    run_root: Path,
    plans: Mapping[str, Sequence[Unit]],
    config: StudyConfig,
    lock: dict[str, Any],
    l_lock: dict[str, Any] | None,
    unit_check: provenance.UnitCheck | None,
) -> None:
    core = runs._run_binding(base, config, lock)
    for name in sorted(plans.keys() - set(OUTPUT_RUNS)):
        directory = run_root / name
        original = _read_json(directory / "manifest.json")
        binding = dict(core)
        checker = unit_check
        legacy = name in CORE_TUNING_RUNS and original.get("lock_sha256") is None
        if legacy or (
            name == "tuning_l"
            and l_lock is not None
            and original.get("config_hash") != l_lock["config_sha256"]
        ):
            binding, old_stamp = _historical_binding(name, original, lock, l_lock, core)
            if old_stamp is not None:
                checker = _legacy_checker(unit_check, old_stamp)
        elif name.endswith("_l") and l_lock is not None:
            extra = (
                runs._controls_l_expected_extra(base, lock)
                if name == "controls_l"
                else runs._dual_lock_binding(base, lock, l_lock)
            )
            binding.update(
                extra,
                lock_sha256=extra["combined_lock_sha256"],
                config_hash=l_lock["config_sha256"],
                protocol_hash=l_lock["protocol_sha256"],
            )
        if name == "controls" and "scratch" not in original:
            binding.pop("scratch")
        if name in ("controls", "controls_l"):
            binding["input_hashes"] = {}
        if legacy:
            manifest = provenance.validate_run(
                directory, plans[name], binding, unit_check=checker, legacy_sessions=True
            )
        else:
            manifest = runs._validate_bound_run(
                base, directory, plans[name], binding, unit_check=checker
            )
        if legacy and not (directory / "completion.json").exists():
            if not provenance.last_session_completed(directory):
                raise provenance.ProvenanceError(
                    f"{directory}: last legacy session did not complete"
                )
        else:
            runs._require_completion(directory, manifest, len(plans[name]))


def _legacy_checker(
    unit_check: provenance.UnitCheck | None,
    old_stamp: tuple[str | None, str | None],
) -> provenance.UnitCheck:
    def check(directory: Path, units: Iterable[Unit], stamp: tuple[str | None, str | None]) -> None:
        if unit_check is not None:
            unit_check(directory, units, old_stamp)
        else:
            store = UnitStore(directory)
            for unit in units:
                _, meta = store.read(unit)
                provenance.check_unit_stamp(directory, unit, meta, old_stamp)

    return check


def _groups(units: Sequence[Unit]) -> dict[tuple[str, str], list[Unit]]:
    by_task = defaultdict(list)
    for unit in units:
        by_task[unit.task, unit.size].append(unit)
    return dict(by_task)


def _etf_keys(config: StudyConfig, excluded: Collection[str]) -> Iterable[tuple[int, int]]:
    if "A1" not in excluded:
        for year in range(config.etf_check.first_year, config.etf_check.last_year + 1):
            for seed in sorted(config.training.ensemble_seeds):
                yield year, seed


def _check_payloads(
    source: BundleSource,
    plans: Mapping[str, Sequence[Unit]],
    config: StudyConfig,
    excluded: Collection[str],
    l_config: FamilyLConfig | None,
) -> None:
    expected = {"README.md", ".gitattributes", "tuning/tuning_subset.json"}
    for name, units in plans.items():
        if name in OUTPUT_RUNS:
            for task, size in _groups(units):
                expected.add(_output_path(name, task, size))
                if size == "all" and task != FORECAST_TASK:
                    expected.add(_seed_path(name, task))
        directory = source.run_root / name
        records = _run_records(directory)
        expected.update(path.relative_to(source.bundle_dir).as_posix() for path in records)
        expected.add(f"runs/{name}/units_index.json")
    expected.update(_state_path(year, seed) for year, seed in _etf_keys(config, excluded))
    if expected != source.manifest["files"].keys():
        raise ValueError("bundle payload inventory differs from the registered plans")
    subset = _read_json(source.bundle_dir / "tuning/tuning_subset.json")
    tasks = {*TUNED_TASKS, "A1S", *(l_config.tasks if l_config is not None else ())}
    if set(subset["selected"]) != tasks:
        raise ValueError("bundle selected tuning tasks differ from the registered plans")
    _check_tuning_subset(subset, config, l_config, plans)


def _run_records(directory: Path) -> list[Path]:
    records = [directory / "manifest.json"]
    completion = directory / "completion.json"
    if completion.is_file():
        records.append(completion)
    if directory.name == "pretest":
        records.append(directory / "receipt.json")
    if directory.name in ("controls", "controls_l"):
        records.extend(directory / name for name in ("verdict.json", "verdict_meta.json"))
    records.extend(
        session / name
        for session in sorted((directory / "sessions").iterdir())
        if session.is_dir()
        for name in ("start.json", "end.json")
    )
    if any(not path.is_file() for path in records):
        raise ValueError(f"{directory}: missing copied run record")
    return records


def _copy_run(directory: Path, out: Path, units: Sequence[Unit]) -> None:
    for path in _run_records(directory):
        dest = out / path.relative_to(directory)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    index = {}
    store = UnitStore(directory)
    for unit in sorted(units, key=lambda item: item.unit_id):
        _, meta = store.read(unit)
        index[unit.unit_id] = {
            "git_sha": meta.get("git_sha"),
            "lock_sha256": meta.get("lock_sha256"),
            "sha256": file_sha256(directory / unit.relative_path),
        }
    _write_json(out / "units_index.json", index)


def _save_task(path: Path, outputs: TaskOutputs) -> None:
    arrays = {
        "years": np.asarray(outputs.years, dtype=np.int64),
        "seeds": np.asarray(outputs.seeds, dtype=np.int64),
        "rows": outputs.rows,
        "fold_year": outputs.fold_year,
        "train_year": np.asarray(list(outputs.train_value), dtype=np.int64),
        "train_value": np.asarray(list(outputs.train_value.values()), dtype=np.float64),
    }
    for key in OPTIONAL_ARRAYS:
        value = getattr(outputs, key)
        if value is not None:
            arrays[key] = value
    _save_arrays(path, arrays)


def _seed_series(
    source: DirectorySource,
    run: str,
    outputs: TaskOutputs,
    panel: Panel,
    config: StudyConfig,
) -> dict[str, NDArray[np.float64]]:
    from aatc.study5.evaluate import arrays_of, kappa_of, path
    from aatc.study5.simulator import get_simulator

    store = UnitStore(source.run_root / run)
    series: dict[str, list[NDArray[np.float64]]] = defaultdict(list)
    simulator = get_simulator(panel.active.shape[1])
    for seed in outputs.seeds:
        weights = np.concatenate(
            [
                store.read(Unit(outputs.task, year, "all", seed))[0]["weights"]
                for year in outputs.years
            ]
        )
        sim = arrays_of(path(panel, weights, outputs.rows, simulator, kappa_of(config)))
        series["net_return"].append(sim.net)
        series["turnover"].append(sim.turnover)
        series["max_weight"].append(weights.max(axis=1))
        series["top3_weight"].append(np.sort(weights, axis=1)[:, -3:].sum(axis=1))
        series["effective_n"].append(1 / np.square(weights).sum(axis=1))
    return {name: np.stack(values) for name, values in series.items()}


def _tuning_subset(
    source: DirectorySource,
    config: StudyConfig,
    l_config: FamilyLConfig | None,
) -> dict[str, Any]:
    from aatc.study5.evaluate import GAP_TASKS

    selected: dict[str, Any] = {}
    gaps = {}
    for task in (*TUNED_TASKS, "A1S"):
        values = source.tuning_values(config, source.run_root / "tuning", task)
        if values is None:
            raise ValueError(f"selected tuning checkpoint missing for {task}")
        selected[task] = _tuning_record(values)
        if task in GAP_TASKS:
            gaps[task] = values.gap()
    if l_config is not None:
        store = UnitStore(source.run_root / "tuning_l")
        fold = config.split.tuning.validation_first_year
        for task in l_config.tasks:
            size = encode_l_size(task, frozen_l_recipe(l_config, task))
            seeds = tuple(sorted(seeds_for_family_l(l_config, task, tuning=True)))
            validation = tuple(
                float(store.read(Unit(task, fold, size, seed))[0]["validation"][0])
                for seed in seeds
            )
            selected[task] = _tuning_record(
                TuningValues("tuning_l", size, seeds, validation, None, None)
            )
    return {"tuning_gap": gaps, "selected": selected}


def _tuning_record(values: TuningValues) -> dict[str, Any]:
    return {
        **asdict(values),
        "mean_validation": float(np.mean(values.validation)),
        "mean_train_value": float(np.mean(values.train_value))
        if values.train_value is not None
        else None,
    }


def _check_tuning_subset(
    subset: dict[str, Any],
    config: StudyConfig,
    l_config: FamilyLConfig | None,
    plans: Mapping[str, Sequence[Unit]],
) -> None:
    from aatc.study5.evaluate import GAP_TASKS, tuning_source
    from aatc.study5.tasks import parse_tuning_recipe

    gaps = {}
    fold = config.split.tuning.validation_first_year
    for task, record in subset["selected"].items():
        values = TuningValues(
            record["run"],
            record["size"],
            tuple(record["seeds"]),
            tuple(record["validation"]),
            tuple(record["train_value"]) if record["train_value"] is not None else None,
            record["epochs"],
        )
        if l_config is not None and task in l_config.tasks:
            valid_recipe = (
                values.run == "tuning_l"
                and values.size == encode_l_size(task, frozen_l_recipe(l_config, task))
                and values.epochs is None
                and values.train_value is None
            )
            seeds = seeds_for_family_l(l_config, task, tuning=True)
        else:
            recipe = config.training.a1s if task == "A1S" else getattr(config.training.tuned, task)
            rho = recipe.rho if task in ("A1", "A1S") else 0.0
            valid_recipe = (
                values.run
                == ("tuning_ext" if task == "A1S" else tuning_source(config, "tuning", task).name)
                and parse_tuning_recipe(values.size) == (recipe.lr, recipe.weight_decay, rho)
                and values.epochs == recipe.epochs
                and values.train_value is not None
                and len(values.train_value) == len(values.seeds)
            )
            seeds = config.training.tuning_seeds
        unit_task = "A1" if task == "A1S" else task
        plan = set(plans.get(values.run, ()))
        if (
            not valid_recipe
            or values.seeds != tuple(sorted(seeds))
            or len(values.validation) != len(values.seeds)
            or not all(Unit(unit_task, fold, values.size, seed) in plan for seed in values.seeds)
            or _json_bytes(record) != _json_bytes(_tuning_record(values))
        ):
            raise ValueError(f"invalid selected tuning values for {task}")
        if task in GAP_TASKS:
            gaps[task] = values.gap()
    if subset["tuning_gap"] != gaps:
        raise ValueError("bundle tuning gap differs from the selected tuning values")


def verify_bundle(root: str | Path = ".", bundle_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify all bundle bytes, frozen plans, source records and lock bindings."""
    from aatc.study5 import tables

    base = Path(root)
    source = BundleSource(base / DEFAULT_BUNDLE if bundle_dir is None else bundle_dir, root=base)
    config, lock, l_config, l_lock = tables.evaluation_config(base)
    excluded = tables.load_excluded(source=source, lock=lock, l_lock=l_lock, root=base)
    source.validate(base, "test", config, lock, excluded, l_config, l_lock)
    return source.manifest


def _finish_manifest(out: Path, document: dict[str, Any]) -> dict[str, Any]:
    # Including the manifest in the total can change the number of digits in the manifest.
    other_bytes = _total(document["files"])
    total = other_bytes
    while True:
        document["total_bytes"] = total
        manifest = {**document, "manifest_sha256": _digest(_json_bytes(document))}
        encoded = _json_bytes(manifest)
        if total == other_bytes + len(encoded):
            (out / MANIFEST).write_bytes(encoded)
            return manifest
        total = other_bytes + len(encoded)


def _windows_file_operation(operation: Callable[[], object]) -> None:
    """Allow transient Windows sharing violations to clear; propagate other failures."""
    for attempt in range(10):
        try:
            operation()
            return
        except OSError as error:
            if (
                sys.platform != "win32"
                or not (
                    isinstance(error, PermissionError)
                    or getattr(error, "winerror", None) in (32, 33, 145, 303)
                )
                or attempt == 9
            ):
                raise
            time.sleep(0.05 * (attempt + 1))


def export_bundle(root: str | Path = ".", out_dir: str | Path | None = None) -> dict[str, Any]:
    """Export lossless evaluation inputs from the completed, clean Study 5 runs."""
    from aatc.study5 import tables

    base = Path(root)
    out = (base / DEFAULT_BUNDLE if out_dir is None else Path(out_dir)).resolve()
    source = DirectorySource(base / tables.RUN_ROOT)
    protected = (source.run_root, *[base / folder for folder in tables.FINAL_DIRS.values()])
    if any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out) for p in protected):
        raise ValueError("bundle output must be separate from original runs and final tables")
    if out.exists():
        BundleSource(out, root=base)

    config, lock, l_config, l_lock = tables.evaluation_config(base)
    excluded = tables.load_excluded(source=source, lock=lock, l_lock=l_lock, root=base)
    plans = _plans(config, excluded, l_config)
    manifests = runs.validate_consumed_runs(
        base, source.run_root, "test", config, lock, excluded, l_config=l_config, l_lock=l_lock
    )
    _validate_supporting_runs(base, source.run_root, plans, config, lock, l_lock, None)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base, text=True).strip()
    tuning = _tuning_subset(source, config, l_config)

    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".s5-bundle-{uuid4().hex[:12]}"
    # Use the parent directory's native permissions on Windows.
    staging.mkdir()
    previous = staging / "previous"
    published = False
    try:
        staged = staging / "bundle"
        staged.mkdir()
        (staged / "README.md").write_bytes(_README.encode("utf-8"))
        (staged / ".gitattributes").write_bytes(b"/runs/** -text\n")
        for name, units in plans.items():
            _copy_run(source.run_root / name, staged / "runs" / name, units)
        for phase, names in (("pretest", ("pretest",)), ("test", OUTPUT_RUNS[1:])):
            panel = build_panel(config, base, phase=phase)  # type: ignore[arg-type]
            for name in names:
                if name not in plans:
                    continue
                manifest = manifests[name]
                stamp = (manifest["git_sha"], manifest["lock_sha256"])
                for (task, size), units in _groups(plans[name]).items():
                    years = sorted({unit.fold for unit in units})
                    seeds = sorted({unit.seed for unit in units})
                    outputs = source.task(name, task, years, seeds, size, expected_stamp=stamp)
                    _save_task(staged / _output_path(name, task, size), outputs)
                    if size == "all" and outputs.weights is not None:
                        _save_arrays(
                            staged / _seed_path(name, task),
                            _seed_series(source, name, outputs, panel, config),
                        )
        for year, seed in _etf_keys(config, excluded):
            wf = manifests["walkforward"]
            state = source.a1_state(
                "walkforward", year, seed, expected_stamp=(wf["git_sha"], wf["lock_sha256"])
            )
            if not state:
                raise ValueError(f"A1 {year} seed {seed}: saved state missing")
            _save_arrays(staged / _state_path(year, seed), state)
        _write_json(staged / "tuning/tuning_subset.json", tuning)
        manifest = _finish_manifest(
            staged,
            {
                "schema": SCHEMA,
                "runs": sorted(plans),
                "sources": _sources(source.run_root, plans),
                "locks": tables.evaluation_locks(base, family_l=l_lock is not None),
                "repository_git_sha": git_sha,
                "files": _inventory(staged),
            },
        )
        if out.exists():
            if BundleSource(out, root=base).manifest == manifest:
                return manifest
            _windows_file_operation(lambda: out.rename(previous))
        try:
            _windows_file_operation(lambda: staged.rename(out))
            published = True
        except OSError:
            if previous.exists():
                _windows_file_operation(lambda: previous.rename(out))
            raise
    finally:
        if staging.resolve().parent == out.parent and (published or not previous.exists()):
            _windows_file_operation(lambda: shutil.rmtree(staging))
    return manifest
