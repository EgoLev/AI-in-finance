"""Write the Study 5 evaluation tables (UTF-8, LF; CSV for tables, JSON for documents).

`run_evaluation` is the callable the command line wires up; it reads finished runs and
never trains. Nothing is written unless a caller passes (or accepts) an output folder.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aatc.data.snapshot import file_sha256
from aatc.study5 import provenance
from aatc.study5.bundle import BundleSource, DirectorySource, RunSource
from aatc.study5.config import StudyConfig, load_config, require_frozen, verify_freeze
from aatc.study5.evaluate import evaluate_all, run_etf_continuity, tuning_source
from aatc.study5.family_l_config import (
    FAMILY_L_CONFIG_PATH,
    FAMILY_L_LOCK_PATH,
    FAMILY_L_PROTOCOL_PATH,
    FAMILY_L_TASKS,
    FamilyLConfig,
    combined_lock_sha256,
    family_l_lock_sha256,
    load_family_l_config,
    require_family_l_frozen,
    verify_family_l_freeze,
)
from aatc.study5.panel import build_panel
from aatc.study5.runs import validate_consumed_runs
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
        if value:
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
    """Primary and secondary inference, family M/L decisions, and the hard-stop status."""
    stops = results["hard_stops"]
    out: dict[str, Any] = {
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
    if "family_l" in results:
        out["family_l"] = results["family_l"]["holm"]
    if "inference_status" in results:
        out["inference_status"] = results["inference_status"]
    return out


def write_tables(
    results: Mapping[str, Any],
    out_dir: str | Path = FINAL_DIRS["test"],
    *,
    sources: Mapping[str, Any] | None = None,
    locks: Mapping[str, str | None] | None = None,
    repository_git_sha: str | None = None,
) -> list[str]:
    """Write the tables, summary and deterministic manifest of output file hashes."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "tables_manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        for name in previous.get("files", {}) if isinstance(previous, dict) else previous:
            if isinstance(name, str) and Path(name).name == name and name != manifest.name:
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
        if isinstance(value, Mapping | list):
            _emit(out, name, value, written)
    _write_json(out / "summary.json", summary_of(results))
    written.append("summary.json")
    _write_json(
        manifest,
        {
            "schema": "study5-tables-manifest-1",
            "phase": results["phase"],
            "files": {
                name: file_sha256(out / name) for name in sorted(written) if name != manifest.name
            },
            "sources": sources or {},
            "locks": locks or {},
            "excluded": sorted(results["excluded"]) if sources is not None else [],
            "repository_git_sha": repository_git_sha,
        },
    )
    return sorted(written)


def _file_sha256_if_present(path: Path) -> str | None:
    try:
        return file_sha256(path)
    except FileNotFoundError:
        return None


def _source(run_dir: Path, manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Record the available identity fields and hash the source files as stored."""
    path = run_dir / "manifest.json"
    completion = run_dir / "completion.json"
    if manifest is None:
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            manifest, digest = {}, None
        else:
            manifest = json.loads(raw)
            if not isinstance(manifest, dict):
                raise ValueError(f"invalid source manifest: {path}")
            digest = hashlib.sha256(raw).hexdigest()
        completion_digest = _file_sha256_if_present(completion)
    else:
        digest = file_sha256(path)
        completion_digest = file_sha256(completion)
    source = {
        key: manifest.get(key)
        for key in (
            "git_sha",
            "dirty",
            "scratch",
            "lock_sha256",
            "core_lock_sha256",
            "family_l_lock_sha256",
            "combined_lock_sha256",
        )
    }
    source.update(
        manifest_sha256=digest,
        sessions=sorted(path.name for path in (run_dir / "sessions").glob("*") if path.is_dir()),
        completion_sha256=completion_digest,
    )
    if run_dir.name in ("controls", "controls_l"):
        source["verdict_sha256"] = _file_sha256_if_present(run_dir / "verdict.json")
    return source


def _check_verdict_meta(
    path: Path,
    lock: Mapping[str, Any],
    label: str,
    expected_extra: Mapping[str, Any] | None = None,
) -> None:
    meta_path = path.with_name("verdict_meta.json")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"missing or invalid {label} verdict metadata: {meta_path}") from error
    if not isinstance(meta, dict) or any(
        meta.get(key) != lock[lock_key]
        for key, lock_key in (
            ("config_hash", "config_sha256"),
            ("protocol_hash", "protocol_sha256"),
        )
    ):
        raise ValueError(f"{label} verdict metadata hashes differ from current lock")
    if expected_extra is not None and any(meta.get(k) != v for k, v in expected_extra.items()):
        raise ValueError(f"{label} verdict metadata dual-lock hashes differ from current locks")


def load_excluded(
    run_root: str | Path = RUN_ROOT,
    lock: Mapping[str, Any] | None = None,
    *,
    l_lock: Mapping[str, Any] | None = None,
    source: RunSource | None = None,
    root: str | Path | None = None,
) -> frozenset[str]:
    """Models excluded by core `controls` and (when locked) `controls_l` verdicts."""
    reader = DirectorySource(run_root) if source is None else source
    directory = reader.run_root
    path = directory / "controls" / "verdict.json"
    if not path.exists():
        raise FileNotFoundError(f"controls verdict missing: {path}")
    if root is None and isinstance(source, BundleSource):
        root = source.root
    base = (
        Path(root)
        if root is not None
        else (directory.parents[2] if len(directory.parents) >= 3 else Path("."))
    )
    if lock is None:
        lock = verify_freeze(
            base / "configs/study5.yaml",
            base / "docs/study5/PROTOCOL.md",
            base / "configs/study5.lock",
        )
    _check_verdict_meta(path, lock, "controls")
    verdict = json.loads(path.read_text(encoding="utf-8"))
    excluded_core = frozenset(
        task
        for task in (*ALLOCATOR_TASKS, FORECAST_TASK)
        if verdict.get(task, {}).get("passed") is not True
    )
    if l_lock is None:
        return excluded_core
    l_path = directory / "controls_l" / "verdict.json"
    if not l_path.exists():
        raise FileNotFoundError(f"controls_l verdict missing: {l_path}")
    extra: dict[str, Any] = {
        "core_config_hash": str(lock["config_sha256"]),
        "core_protocol_hash": str(lock["protocol_sha256"]),
    }
    if (base / "configs/study5.lock").exists() and (base / FAMILY_L_LOCK_PATH).exists():
        extra.update(
            {
                "combined_lock_sha256": combined_lock_sha256(base),
                "core_lock_sha256": provenance.lock_sha256(base),
                "family_l_lock_sha256": family_l_lock_sha256(base),
            }
        )
    _check_verdict_meta(l_path, l_lock, "controls_l", expected_extra=extra)
    l_verdict = json.loads(l_path.read_text(encoding="utf-8"))
    excluded_l = frozenset(
        task for task in FAMILY_L_TASKS if l_verdict.get(task, {}).get("passed") is not True
    )
    return excluded_core | excluded_l


def evaluation_config(
    base: Path,
) -> tuple[StudyConfig, dict[str, Any], FamilyLConfig | None, dict[str, Any] | None]:
    """Read and verify the committed core and optional Family L freezes."""
    config_path = base / "configs" / "study5.yaml"
    lock = verify_freeze(
        config_path, base / "docs" / "study5" / "PROTOCOL.md", base / "configs" / "study5.lock"
    )
    config = load_config(config_path)
    require_frozen(config)
    l_config = None
    l_lock = None
    if (base / FAMILY_L_LOCK_PATH).exists() and (base / FAMILY_L_CONFIG_PATH).exists():
        l_lock = verify_family_l_freeze(
            base / FAMILY_L_CONFIG_PATH,
            base / FAMILY_L_PROTOCOL_PATH,
            base / FAMILY_L_LOCK_PATH,
        )
        l_config = load_family_l_config(base / FAMILY_L_CONFIG_PATH)
        require_family_l_frozen(l_config)
    return config, lock, l_config, l_lock


def evaluation_locks(base: Path, *, family_l: bool) -> dict[str, str | None]:
    """Verify and return core and optional Family L lock metadata for evaluation."""
    return {
        "core_lock_sha256": provenance.lock_sha256(base),
        "family_l_lock_sha256": family_l_lock_sha256(base) if family_l else None,
        "combined_lock_sha256": combined_lock_sha256(base) if family_l else None,
    }


def run_evaluation(
    root: str | Path,
    out_dir: str | Path | None = None,
    *,
    phase: str = "test",
    excluded: Collection[str] | None = None,
    source: RunSource | None = None,
) -> dict[str, Any]:
    """Verify the freeze, rebuild the panel, evaluate the finished runs and write the tables.

    `root` is the repository root. `out_dir` defaults to `results/study5/final` (test) or
    `results/study5/final_pretest` (pretest) under `root`. Without `excluded` the controls
    verdict file is required.
    """
    base = Path(root)
    config, lock, l_config, l_lock = evaluation_config(base)
    reader = DirectorySource(base / RUN_ROOT) if source is None else source
    runs = reader.run_root
    source_arg = {} if source is None else {"source": source}
    if excluded is not None:
        skipped = frozenset(excluded)
    elif source is not None:
        skipped = load_excluded(runs, lock, l_lock=l_lock, source=source, root=base)
    elif l_lock is not None:
        skipped = load_excluded(runs, lock, l_lock=l_lock)
    else:
        skipped = load_excluded(runs, lock)
    if isinstance(source, BundleSource):
        manifests = source.validate(base, phase, config, lock, skipped, l_config, l_lock)
    else:
        manifests = validate_consumed_runs(
            base, runs, phase, config, lock, skipped, l_config=l_config, l_lock=l_lock
        )
    stamps = {name: (data["git_sha"], data["lock_sha256"]) for name, data in manifests.items()}
    sources = {name: _source(runs / name, data) for name, data in manifests.items()}
    for name in ("controls", "controls_l") if l_lock is not None else ("controls",):
        if (runs / name / "verdict.json").exists():
            sources[name] = _source(runs / name)
    locks = evaluation_locks(base, family_l=l_lock is not None)
    panel = build_panel(config, base, phase=phase)  # type: ignore[arg-type]
    tuning = runs / "tuning"
    results = evaluate_all(
        config,
        panel,
        runs,
        phase=phase,
        excluded=skipped,
        tuning_dir=tuning if tuning.exists() else None,
        l_config=l_config,
        run_stamps=stamps,
        **source_arg,
    )
    for task in results["family_m"].get("m5_gap", {}):
        directory = tuning_source(config, tuning, task)
        if directory.name not in sources:
            sources[directory.name] = _source(directory)
    if (
        phase == "test"
        and "A1" not in skipped
        and results["hard_stops"]["s5_2"]["ok"]
        and results["hard_stops"]["s5_4"]["ok"]
    ):
        results["etf_continuity"] = run_etf_continuity(
            base, config, panel, expected_stamp=stamps["walkforward"], **source_arg
        )
    target = base / FINAL_DIRS[phase] if out_dir is None else Path(out_dir)
    write_tables(results, target, sources=sources, locks=locks)
    return results
