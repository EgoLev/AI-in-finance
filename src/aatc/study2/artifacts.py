"""Exclusive atomic Study2 artifacts; reviewed decoder cannot reach another study's state."""

from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from aatc.study2.seal import digest


def within(root: Path, path: Path) -> Path:
    """Require this study's artifact namespace before any fitted-state read/write."""
    resolved = path.resolve()
    if (root / "results/study2").resolve() not in resolved.parents:
        raise PermissionError("only Study2 artifact paths are allowed")
    return resolved


def publish(path: Path, raw: bytes) -> None:
    """Fsync a private temporary file; link exclusively so an interrupted unit is unpublished."""
    if os.name == "nt":
        absolute = str(path.resolve())
        path = Path(absolute if absolute.startswith("\\\\?\\") else "\\\\?\\" + absolute)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)  # Atomic, exclusive on Windows/Unix; never replace completed data.
    finally:
        temporary.unlink(missing_ok=True)


def publish_json(path: Path, value: dict[str, Any]) -> None:
    publish(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def write_arrays(
    root: Path, path: Path, arrays: dict[str, npt.NDArray[Any]], metadata: dict[str, Any]
) -> None:
    """Publish one complete unit: deterministic arrays plus signed-by-hash provenance, no pickle."""
    path = within(root, path)
    stream = io.BytesIO()
    np.savez(
        stream, **cast(Any, arrays), __metadata__=np.array(json.dumps(metadata, sort_keys=True))
    )
    publish(path, stream.getvalue())


def read_arrays(root: Path, path: Path, expected: str) -> dict[str, npt.NDArray[Any]]:
    """Decode hash-verified own-study primitive arrays; never arbitrary Python objects."""
    path = within(root, path)
    if digest(path) != expected:
        raise ValueError("artifact hash changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}
