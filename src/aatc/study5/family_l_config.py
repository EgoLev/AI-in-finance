"""Typed configuration and freeze verification for Study 5 secondary Family L (D-119)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

FAMILY_L_CONFIG_PATH = "configs/study5_family_l.yaml"
FAMILY_L_PROTOCOL_PATH = "docs/study5/PROTOCOL_FAMILY_L.md"
FAMILY_L_LOCK_PATH = "configs/study5_family_l.lock"
FAMILY_L_TASKS: tuple[str, str, str] = ("L1", "L2", "L3")


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AllocationRule(_FrozenModel):
    """Fixed rank-tilt strength and tie-handling settings for Family L."""

    tilt_strength: PositiveFloat
    rank_ties: Literal["average"]


class FamilyLInference(_FrozenModel):
    """Registered Holm hypothesis names for Family L."""

    holm_family_l: tuple[str, ...]

    @model_validator(mode="after")
    def validate_hypotheses(self) -> FamilyLInference:
        expected = ("HL1_B0", "HL2_B0", "HL3_B0", "HA1_L1", "HA1_L2", "HA1_L3")
        if self.holm_family_l != expected:
            raise ValueError(f"holm_family_l must equal {expected}")
        return self


class RidgeSpec(_FrozenModel):
    """Hyperparameter grid and solver configuration for Ridge model L1."""

    kind: Literal["ridge"]
    solver: Literal["cholesky"]
    fit_intercept: bool
    seeds_tuning: tuple[int, ...]
    seeds_ensemble: tuple[int, ...]
    alpha_per_obs_grid: tuple[PositiveFloat, ...]


class HGBRSpec(_FrozenModel):
    """Hyperparameter grid and tree settings for HistGradientBoosting model L2."""

    kind: Literal["hist_gradient_boosting"]
    loss: Literal["squared_error"]
    min_samples_leaf: PositiveInt
    l2_regularization: NonNegativeFloat
    early_stopping: Literal[False]
    max_bins: PositiveInt
    seeds_tuning: tuple[int, ...]
    seeds_ensemble: tuple[int, ...]
    max_iter_grid: tuple[PositiveInt, ...]
    learning_rate_grid: tuple[PositiveFloat, ...]
    max_leaf_nodes_grid: tuple[PositiveInt, ...]


class RFSpec(_FrozenModel):
    """Hyperparameter grid and forest settings for Random Forest model L3."""

    kind: Literal["random_forest"]
    n_estimators: PositiveInt
    min_samples_leaf: PositiveInt
    max_samples: PositiveFloat
    n_jobs: Literal[1]
    seeds_tuning: tuple[int, ...]
    seeds_ensemble: tuple[int, ...]
    max_depth_grid: tuple[PositiveInt, ...]
    max_features_grid: tuple[PositiveFloat, ...]


class FamilyLModels(_FrozenModel):
    """Container for L1, L2, and L3 model specifications."""

    L1: RidgeSpec
    L2: HGBRSpec
    L3: RFSpec


class TunedL1(_FrozenModel):
    """Frozen hyperparameter slot for Ridge model L1."""

    alpha_per_obs: PositiveFloat | None = None

    @model_validator(mode="after")
    def validate_slot(self) -> TunedL1:
        return self


class TunedL2(_FrozenModel):
    """Frozen hyperparameter slot for HistGradientBoosting model L2."""

    max_iter: PositiveInt | None = None
    learning_rate: PositiveFloat | None = None
    max_leaf_nodes: PositiveInt | None = None

    @model_validator(mode="after")
    def all_or_none(self) -> TunedL2:
        values = (self.max_iter, self.learning_rate, self.max_leaf_nodes)
        if any(v is None for v in values) and not all(v is None for v in values):
            raise ValueError("tuned L2 slot must be completely empty or completely filled")
        return self


class TunedL3(_FrozenModel):
    """Frozen hyperparameter slot for Random Forest model L3."""

    max_depth: PositiveInt | None = None
    max_features: PositiveFloat | None = None

    @model_validator(mode="after")
    def all_or_none(self) -> TunedL3:
        values = (self.max_depth, self.max_features)
        if any(v is None for v in values) and not all(v is None for v in values):
            raise ValueError("tuned L3 slot must be completely empty or completely filled")
        return self


class FamilyLTuned(_FrozenModel):
    """Frozen per-task hyperparameter slots populated at Freeze L-B."""

    L1: TunedL1
    L2: TunedL2
    L3: TunedL3


class FamilyLConfig(_FrozenModel):
    """Top-level validated configuration for Study 5 Family L."""

    version: str
    frozen: bool
    tasks: tuple[str, ...]
    allocation: AllocationRule
    inference: FamilyLInference
    models: FamilyLModels
    tuned: FamilyLTuned

    @model_validator(mode="after")
    def validate_tasks(self) -> FamilyLConfig:
        if self.tasks != FAMILY_L_TASKS:
            raise ValueError(f"Family L tasks must equal {FAMILY_L_TASKS}")
        return self


def load_family_l_config(path: str | Path = FAMILY_L_CONFIG_PATH) -> FamilyLConfig:
    """Parse `configs/study5_family_l.yaml`, including empty Freeze L-A tuned slots."""
    return FamilyLConfig.model_validate(yaml.safe_load(Path(path).read_bytes()))


def require_family_l_frozen(config: FamilyLConfig) -> None:
    """Raise if the Family L configuration is not marked frozen."""
    if not config.frozen:
        raise ValueError("Study 5 Family L real runs require a frozen configuration")


def family_l_tuned_complete(config: FamilyLConfig) -> bool:
    """Return True if all three Family L tuned slots are populated."""
    return (
        config.tuned.L1.alpha_per_obs is not None
        and config.tuned.L2.max_iter is not None
        and config.tuned.L2.learning_rate is not None
        and config.tuned.L2.max_leaf_nodes is not None
        and config.tuned.L3.max_depth is not None
        and config.tuned.L3.max_features is not None
    )


def family_l_lock_sha256(root: str | Path = ".") -> str:
    """Return the SHA-256 hex digest of configs/study5_family_l.lock."""
    path = Path(root) / FAMILY_L_LOCK_PATH
    if not path.exists():
        raise ValueError(f"missing Family L lock file: {path}")
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def combined_lock_sha256(root: str | Path = ".") -> str:
    """Single SHA-256 binding `configs/study5.lock` and `configs/study5_family_l.lock`."""
    from aatc.study5 import provenance

    core_sha = provenance.lock_sha256(root)
    l_sha = family_l_lock_sha256(root)
    return hashlib.sha256(f"{core_sha}:{l_sha}".encode("ascii")).hexdigest()


def verify_family_l_freeze(
    config_path: str | Path = FAMILY_L_CONFIG_PATH,
    protocol_path: str | Path = FAMILY_L_PROTOCOL_PATH,
    lock_path: str | Path = FAMILY_L_LOCK_PATH,
) -> dict[str, object]:
    """Verify both frozen Family L files against `configs/study5_family_l.lock` (LF-normalised)."""
    lock: dict[str, object] = json.loads(Path(lock_path).read_bytes())
    for key, path in (("protocol_sha256", protocol_path), ("config_sha256", config_path)):
        digest = hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if lock.get(key) != digest:
            raise ValueError(f"Family L lock mismatch: {key}")
    data = yaml.safe_load(Path(config_path).read_bytes().decode("utf-8"))
    tuned = data.pop("tuned")
    data.pop("version", None)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    if lock.get("config_without_tuned_sha256") != digest:
        raise ValueError("Family L lock mismatch: config_without_tuned_sha256")
    tuned_canonical = json.dumps(tuned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    tuned_digest = hashlib.sha256(tuned_canonical.encode("ascii")).hexdigest()
    if "tuned_sha256" in lock and lock.get("tuned_sha256") != tuned_digest:
        raise ValueError("Family L lock mismatch: tuned_sha256")
    la = lock["freeze_la"]
    if not isinstance(la, dict):
        raise ValueError("invalid Freeze LA metadata")
    if la.get("protocol_sha256") != lock["protocol_sha256"]:
        raise ValueError("the Family L protocol differs from Freeze LA")
    if la.get("config_without_tuned_sha256") != digest:
        raise ValueError("the Family L config differs from Freeze LA outside tuned")
    if data.get("frozen") is not True:
        raise ValueError("the locked Family L config is not marked frozen")
    if lock.get("freeze") == "LB" and not all(
        tuned.get(task) is not None and all(v is not None for v in tuned[task].values())
        for task in FAMILY_L_TASKS
    ):
        raise ValueError("Freeze LB requires all Family L tuned slots")
    if lock.get("freeze") == "LA" and not all(
        value is None for slot in tuned.values() for value in slot.values()
    ):
        raise ValueError("Freeze LA requires an empty tuned block")
    return lock
