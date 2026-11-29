"""Immutable storage for independently computed study units."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from aatc.walkforward import RunStore, artifact_hashes


@dataclass(frozen=True)
class Unit:
    """Identifier tuple (task, fold, size, seed) for one atomic Study 5 work unit."""

    task: str
    fold: int
    size: str
    seed: int

    def __post_init__(self) -> None:
        for value in (self.task, self.size):
            if not value or not all(c.isalnum() or c in "-_" for c in value):
                raise ValueError("unit task and size must be simple identifiers")

    @property
    def unit_id(self) -> str:
        return f"{self.task}/{self.fold}/{self.size}_s{self.seed}"

    @property
    def relative_path(self) -> str:
        return f"units/{self.unit_id}.npz"


class UnitStore:
    """Atomic, exclusive-link on-disk store for completed Study 5 unit arrays."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.store = RunStore(self.run_dir, self.run_dir / ".staging")

    def read(self, unit: Unit) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        with np.load(self.run_dir / unit.relative_path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["__meta__"].item()))
            return {key: archive[key] for key in archive.files if key != "__meta__"}, meta

    def done(self, unit: Unit) -> bool:
        try:
            self.read(unit)
            return True
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return False

    def write(self, unit: Unit, arrays: dict[str, NDArray[Any]], meta: dict[str, Any]) -> None:
        if "__meta__" in arrays or any(value.dtype.hasobject for value in arrays.values()):
            raise ValueError("reserved key or object array")
        encoded = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream = io.BytesIO()
        np.savez(stream, **{**arrays, "__meta__": np.asarray(encoded)})  # type: ignore[arg-type]
        try:
            self.store.publish(unit.relative_path, stream.getvalue())
        except FileExistsError:
            old, old_meta = self.read(unit)
            if (
                old.keys() != arrays.keys()
                or old_meta != meta
                or any(
                    not np.array_equal(old[key], value, equal_nan=value.dtype.kind in "fc")
                    for key, value in arrays.items()
                )
            ):
                raise ValueError(f"immutable unit differs: {unit.unit_id}") from None

    def completed(self) -> set[Unit]:
        result: set[Unit] = set()
        for path in (self.run_dir / "units").glob("*/*/*_s*.npz"):
            try:
                size, seed = path.stem.rsplit("_s", 1)
                unit = Unit(path.parent.parent.name, int(path.parent.name), size, int(seed))
                if self.done(unit):
                    result.add(unit)
            except ValueError:
                continue
        return result

    def write_fold_complete(self, task: str, fold: int) -> None:
        folder = self.run_dir / "units" / task / str(fold)
        hashes = artifact_hashes(folder)
        hashes.pop("complete.json", None)
        self.store.json(f"units/{task}/{fold}/complete.json", {"artifact_hashes": hashes})
