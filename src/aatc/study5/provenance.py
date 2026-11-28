"""Provenance stamps for immutable study units."""

import hashlib
from pathlib import Path

from aatc.study5.units import UnitStore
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
    path = Path(root) / "configs" / "study5.lock"
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read lock: {path}") from exc
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def current_git_sha() -> str:
    return repository_state()[0]


def check_finished_units(store: UnitStore, run_dir: Path, git_sha: str, lock_hash: str) -> None:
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
