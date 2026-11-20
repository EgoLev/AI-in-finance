"""Typed protocol loading and byte-exact reproducibility checks; no market data access."""

from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aatc import ASSETS, SLEEVES

PositiveInt = Annotated[int, Field(gt=0)]
NonnegativeInt = Annotated[int, Field(ge=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
NonnegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Weekday = Annotated[int, Field(ge=0, le=4)]


class ProtocolModel(BaseModel):
    """Every field is required; nullable calibration values remain explicit in drafts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(ProtocolModel):
    tickers: tuple[str, ...]
    risk_free_ticker: str
    start: date
    cutoff: date
    snapshot_dir: Path
    max_irx_stale_days: PositiveInt


class ScheduleConfig(ProtocolModel):
    primary_weekday: Weekday
    robustness_weekdays: tuple[Weekday, ...]


class SleevesConfig(ProtocolModel):
    momentum_window: PositiveInt
    vol_window: PositiveInt
    cap: Fraction
    a_eligible: tuple[str, ...]
    a_excess_to: str
    b_eligible: tuple[str, ...]
    b_cap_method: Literal["waterfill"]


class FeaturesConfig(ProtocolModel):
    lookback_days: PositiveInt
    mom_windows: tuple[PositiveInt, ...]
    vol_windows: tuple[PositiveInt, ...]
    corr_window: PositiveInt
    rel_window: PositiveInt
    shadow_mom_window: PositiveInt
    shadow_dd_window: PositiveInt
    annualize_daily: PositiveInt
    zscore_clip: PositiveFloat


class CostsConfig(ProtocolModel):
    kappa_bps_primary: NonnegativeFloat
    kappa_bps_sensitivity: tuple[NonnegativeFloat, ...]


class EpochsConfig(ProtocolModel):
    linear: PositiveInt | None
    mlp: PositiveInt | None
    transformer: PositiveInt | None
    linear_flat: PositiveInt | None
    mlp_flat: PositiveInt | None


class StaticOptimalConfig(ProtocolModel):
    lr: PositiveFloat
    steps: PositiveInt


class TrainingConfig(ProtocolModel):
    lambda_: PositiveFloat | None = Field(alias="lambda")
    lambda_grid: tuple[PositiveFloat, ...]
    target_vol_annual: PositiveFloat
    gamma: NonnegativeFloat
    optimizer: Literal["adamw"]
    lr: PositiveFloat
    weight_decay: NonnegativeFloat
    grad_clip_norm: PositiveFloat
    epochs: EpochsConfig
    epoch_grid: tuple[PositiveInt, ...]
    smooth_abs_eps: PositiveFloat
    seeds: tuple[NonnegativeInt, ...]
    static_optimal: StaticOptimalConfig
    dtype: Literal["float64"]


class MLPConfig(ProtocolModel):
    hidden: PositiveInt
    dropout: Fraction


class TransformerConfig(ProtocolModel):
    d_model: PositiveInt
    n_heads: PositiveInt
    ff: PositiveInt
    n_layers: PositiveInt
    dropout: Fraction
    pooling: Literal["last"]
    norm_first: bool
    positional: Literal["learned"]


class MLPFlatConfig(ProtocolModel):
    hidden: PositiveInt


class ModelsConfig(ProtocolModel):
    mlp: MLPConfig
    transformer: TransformerConfig
    mlp_flat: MLPFlatConfig


class CalibrationConfig(ProtocolModel):
    dev_end: date
    dev_train_end: date
    calib_seeds: tuple[NonnegativeInt, ...]


class WalkforwardConfig(ProtocolModel):
    first_test_year: PositiveInt
    last_test_year: PositiveInt


class BootstrapConfig(ProtocolModel):
    method: Literal["stationary"]
    mean_block: PositiveInt
    block_sensitivity: tuple[PositiveInt, ...]
    draws: PositiveInt
    seed: NonnegativeInt


class PlaceboConfig(ProtocolModel):
    n: PositiveInt
    phi: Annotated[float, Field(gt=-1, lt=1, allow_inf_nan=False)]
    stationary_sd: PositiveFloat
    seed: NonnegativeInt


class EvaluationConfig(ProtocolModel):
    annualization: PositiveInt
    bootstrap: BootstrapConfig
    placebo: PlaceboConfig
    concentration_top_k: PositiveInt
    case_study_year: PositiveInt


class Protocol(ProtocolModel):
    """Appendix A schema, including dates; loading does not read market observations."""

    version: str
    frozen: bool
    data: DataConfig
    assets: tuple[str, ...]
    sleeves_order: tuple[str, ...]
    schedule: ScheduleConfig
    sleeves: SleevesConfig
    features: FeaturesConfig
    costs: CostsConfig
    training: TrainingConfig
    models: ModelsConfig
    calibration: CalibrationConfig
    walkforward: WalkforwardConfig
    evaluation: EvaluationConfig

    @model_validator(mode="after")
    def fixed_orderings(self) -> Self:
        """Reject permutations that would silently change tensor semantics."""
        if self.assets != ASSETS or self.data.tickers != ASSETS:
            raise ValueError("asset ordering must match ASSETS")
        if self.sleeves_order != SLEEVES:
            raise ValueError("sleeve ordering must match SLEEVES")
        return self


class ProtocolLockError(ValueError):
    """A frozen protocol is missing its lock or differs from the locked bytes."""


def load_protocol(path: str | Path) -> Protocol:
    """Validate protocol dates and parameters without reading any market observations."""
    return Protocol.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def protocol_sha256(path: str | Path) -> str:
    """Hash the exact protocol bytes, including comments and line endings."""
    return sha256(Path(path).read_bytes()).hexdigest()


def verify_protocol_lock(path: str | Path, lock_path: str | Path | None = None) -> None:
    """Require a matching lock only for frozen protocols; never changes either file."""
    source = Path(path)
    if not load_protocol(source).frozen:
        return
    lock = Path(lock_path) if lock_path is not None else source.with_suffix(".lock")
    if not lock.is_file():
        raise ProtocolLockError(f"Frozen protocol is missing lock: {lock}")
    if lock.read_text(encoding="utf-8").strip() != protocol_sha256(source):
        raise ProtocolLockError("Frozen protocol sha256 does not match its lock")
