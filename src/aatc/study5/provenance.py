"""Provenance stamps for immutable study units."""

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from aatc.study5.units import Unit, UnitStore
from aatc.walkforward import repository_state


def _shown(run_dir: Path) -> str:
    """The run folder as the human should delete it: relative to the checkout when possible."""
    path = Path(run_dir).resolve()
    try:
        return path.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class ProvenanceError(ValueError):
    """A completed unit belongs to another checkout or lock."""


def lock_sha256(root: str | Path = ".") -> str:
    """Return the SHA-256 hex digest of configs/study5.lock."""
    path = Path(root) / "configs" / "study5.lock"
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read lock: {path}") from exc
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def current_git_sha() -> str:
    """Return the current repository HEAD commit SHA."""
    return repository_state()[0]


def last_session_completed(run_dir: Path) -> bool:
    """Require the session with the latest recorded start time to have completed."""
    try:
        starts = list((run_dir / "sessions").glob("*/start.json"))
        if not starts:
            return False
        last = max(starts, key=lambda path: json.loads(path.read_bytes())["time"])
        return bool(
            json.loads(last.with_name("end.json").read_bytes()).get("reason") == "completed"
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def check_unit_stamp(
    run_dir: Path, unit: Unit, meta: dict[str, Any], expected: tuple[str | None, str | None]
) -> None:
    """Refuse unit metadata that does not match the validated run identity."""
    if not isinstance(meta, dict) or (meta.get("git_sha"), meta.get("lock_sha256")) != expected:
        raise ProvenanceError(
            f"provenance: {run_dir}: unit {unit.unit_id} provenance stamp mismatch"
        )


UnitCheck = Callable[[Path, Iterable[Unit], tuple[str | None, str | None]], None]


def validate_run(
    run_dir: Path,
    units: Iterable[Unit],
    binding: dict[str, Any],
    *,
    unit_check: UnitCheck | None = None,
    legacy_sessions: bool = False,
) -> dict[str, Any]:
    """Validate a clean manifest and every planned unit before using saved outputs."""
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("dirty") is not False
            or not isinstance(manifest.get("git_sha"), str)
            or re.fullmatch(r"[0-9a-f]{40}", manifest["git_sha"]) is None
        ):
            raise ValueError("invalid, dirty or mismatching manifest")
        if manifest.get("scratch", False) is not False:
            raise ValueError("scratch run manifest")
        for key, value in binding.items():
            if manifest.get(key) != value:
                raise ValueError(f"manifest mismatch: {key} differs")
        for start in sorted((run_dir / "sessions").glob("*/start.json")):
            session = json.loads(start.read_text(encoding="utf-8"))
            if (
                not isinstance(session, dict)
                or session.get("dirty", not legacy_sessions) is not False
            ):
                raise ValueError(f"dirty or unstamped session: {start.parent.name}")
        stamp = (manifest["git_sha"], manifest.get("lock_sha256"))
        if unit_check is None:
            store = UnitStore(run_dir)
            for unit in units:
                if not store.done(unit):
                    raise ValueError(f"missing unit {unit.unit_id}")
                _, meta = store.read(unit)
                check_unit_stamp(run_dir, unit, meta, stamp)
        else:
            unit_check(run_dir, units, stamp)
    except ProvenanceError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ProvenanceError(f"provenance: {run_dir}: {error}") from error
    return manifest


def check_finished_units(store: UnitStore, run_dir: Path, git_sha: str, lock_hash: str) -> None:
    """Verify every finished unit in a store matches the expected git SHA and lock hash."""
    for unit in sorted(store.completed(), key=lambda item: item.unit_id):
        _, meta = store.read(unit)
        stored_sha, stored_lock = meta.get("git_sha"), meta.get("lock_sha256")
        if stored_sha != git_sha or stored_lock != lock_hash:

            def short(value: object) -> str:
                return "none" if value is None else str(value)[:12]

            raise ProvenanceError(
                f"unit {unit.unit_id}: stored git {short(stored_sha)}, lock {short(stored_lock)}; "
                f"current git {short(git_sha)}, lock {short(lock_hash)}; "
                f"delete {_shown(run_dir)}/ and start the run again"
            )
