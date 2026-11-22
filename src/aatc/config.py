"""Validated, immutable research configuration; no market data is read here."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from aatc import ASSETS, SLEEVES

PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Weekday = Annotated[int, Field(ge=0, le=4)]
ModelName = Literal["linear", "mlp", "transformer", "linear_flat", "mlp_flat", "lstm"]

# Integrity thresholds fixed by TEST_PLAN section 1, not tunable research choices.
BOND_DAILY_RETURN_LIMIT = 0.20
OTHER_DAILY_RETURN_LIMIT = 0.30
ADJCLOSE_ANNUAL_TOLERANCE = 0.001
CALENDAR_DAYS_PER_YEAR = 365.25
ACCOUNTING_ATOL = 1e-12
CPU_THREADS = 1
PASSIVE_EQUITY_WEIGHT = 0.60
IRX_DAYS_PER_YEAR = 365
SUSPICIOUS_DELTA_SHARPE = 0.5
SUSPICIOUS_PLACEBO_PERCENTILE = 99.0
BOOTSTRAP_CI_QUANTILES = (0.025, 0.975)


class FrozenModel(BaseModel):
    """Base for complete, immutable protocol sections (including nested sequences)."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class DataConfig(FrozenModel):
    tickers: tuple[str, ...]
    risk_free_ticker: str
    start: date
    cutoff: date
    snapshot_dir: Path
    max_irx_stale_days: PositiveInt

    @model_validator(mode="after")
    def validate_dates(self) -> Self:
        if self.start >= self.cutoff:
            raise ValueError("data start must precede cutoff")
        return self


class ScheduleConfig(FrozenModel):
    primary_weekday: Weekday
    robustness_weekdays: tuple[Weekday, ...]


class SleevesConfig(FrozenModel):
    momentum_window: PositiveInt
    vol_window: Annotated[int, Field(gt=1)]
    cap: Annotated[float, Field(gt=0, le=1)]
    a_eligible: tuple[str, ...]
    a_excess_to: str
    b_eligible: tuple[str, ...]
    b_cap_method: Literal["waterfill"]


class FeaturesConfig(FrozenModel):
    lookback_days: PositiveInt
    mom_windows: tuple[PositiveInt, ...]
    vol_windows: tuple[PositiveInt, ...]
    corr_window: Annotated[int, Field(gt=1)]
    rel_window: PositiveInt
    shadow_mom_window: PositiveInt
    shadow_dd_window: PositiveInt
    annualize_daily: PositiveInt
    zscore_clip: PositiveFloat


class CostsConfig(FrozenModel):
    kappa_bps_primary: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    kappa_bps_sensitivity: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...]


class EpochsConfig(FrozenModel):
    linear: PositiveInt | None
    mlp: PositiveInt | None
    transformer: PositiveInt | None
    linear_flat: PositiveInt | None
    mlp_flat: PositiveInt | None
    lstm: PositiveInt | None


class OptimizerConfig(FrozenModel):
    lr: PositiveFloat
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ModelOptimizers(FrozenModel):
    linear: OptimizerConfig | None
    mlp: OptimizerConfig | None
    transformer: OptimizerConfig | None
    linear_flat: OptimizerConfig | None
    mlp_flat: OptimizerConfig | None
    lstm: OptimizerConfig | None


class StaticOptimalConfig(FrozenModel):
    lr: PositiveFloat
    steps: PositiveInt


class TrainingConfig(FrozenModel):
    lambda_: PositiveFloat | None = Field(alias="lambda")
    lambda_grid: tuple[PositiveFloat, ...]
    target_vol_annual: PositiveFloat
    gamma: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    optimizer: Literal["adamw"]
    lr: PositiveFloat
    weight_decay: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    grad_clip_norm: PositiveFloat
    optimizers: ModelOptimizers
    lr_grid: tuple[PositiveFloat, ...]
    weight_decay_grid: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...]
    epochs: EpochsConfig
    epoch_grid: tuple[PositiveInt, ...]
    smooth_abs_eps: PositiveFloat
    seeds: tuple[int, ...]
    static_optimal: StaticOptimalConfig
    dtype: Literal["float64"]


class MLPConfig(FrozenModel):
    hidden: PositiveInt
    dropout: Annotated[float, Field(ge=0, lt=1)]


class TransformerConfig(FrozenModel):
    d_model: PositiveInt
    n_heads: PositiveInt
    ff: PositiveInt
    n_layers: PositiveInt
    dropout: Annotated[float, Field(ge=0, lt=1)]
    pooling: Literal["last"]
    norm_first: Literal[True]
    positional: Literal["learned"]
    pos_init_std: PositiveFloat

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        return self


class FlatMLPConfig(FrozenModel):
    hidden: PositiveInt


class LSTMConfig(FrozenModel):
    hidden: PositiveInt
    n_layers: Literal[1]
    batch_first: Literal[True]
    dropout: Annotated[float, Field(ge=0, lt=1)]


class ResidualConfig(FrozenModel):
    space: Literal["allocation"]
    epsilon: PositiveFloat
    projection: Literal["euclidean_simplex"]


class ModelsConfig(FrozenModel):
    excluded: tuple[ModelName, ...]
    residual: ResidualConfig
    mlp: MLPConfig
    transformer: TransformerConfig
    mlp_flat: FlatMLPConfig
    lstm: LSTMConfig


class CalibrationConfig(FrozenModel):
    dev_end: date
    dev_train_end: date
    calib_seeds: tuple[int, ...]
    n_jobs: PositiveInt


class WalkforwardConfig(FrozenModel):
    first_test_year: PositiveInt
    last_test_year: PositiveInt


class BootstrapConfig(FrozenModel):
    method: Literal["stationary"]
    mean_block: PositiveInt
    block_sensitivity: tuple[PositiveInt, ...]
    draws: PositiveInt
    seed: int


class PlaceboConfig(FrozenModel):
    n: PositiveInt
    phi: Annotated[float, Field(gt=-1, lt=1)]
    stationary_sd: PositiveFloat
    seed: int


class EvaluationConfig(FrozenModel):
    annualization: PositiveInt
    bootstrap: BootstrapConfig
    placebo: PlaceboConfig
    concentration_top_k: PositiveInt
    case_study_year: PositiveInt


class Protocol(FrozenModel):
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
    def validate_design(self) -> Self:
        if self.assets != ASSETS or self.data.tickers != ASSETS or self.sleeves_order != SLEEVES:
            raise ValueError("asset and sleeve order must match the fixed package orderings")
        if not self.data.start < self.calibration.dev_train_end < self.calibration.dev_end:
            raise ValueError("calibration dates must be chronological within the data range")
        if self.calibration.dev_end.year >= self.walkforward.first_test_year:
            raise ValueError("calibration must end before the first OOS year")
        if not self.walkforward.first_test_year <= self.walkforward.last_test_year:
            raise ValueError("walk-forward years must be chronological")
        if self.calibration.dev_end >= self.data.cutoff:
            raise ValueError("dev end must precede cutoff")
        if self.frozen and (
            self.training.lambda_ is None
            or any(
                value is None
                for name, value in self.training.epochs.model_dump().items()
                if name not in self.models.excluded
            )
            or any(
                value is None
                for name, value in self.training.optimizers.model_dump().items()
                if name not in self.models.excluded
            )
        ):
            raise ValueError("frozen protocols require calibrated lambda, epochs and optimizers")
        return self


def load_protocol(path: str | Path = "configs/protocol.yaml") -> Protocol:
    """Load all research parameters; dates are configuration, not market observations."""
    # The C safe loader has the same safe constructors without repeated Python tokenization.
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return Protocol.model_validate(yaml.load(Path(path).read_text(encoding="utf-8"), Loader=loader))


def protocol_sha256(path: str | Path = "configs/protocol.yaml") -> str:
    """Hash the exact file bytes, including line endings and comments."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
