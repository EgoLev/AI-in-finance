"""Typed Study 5 configuration and verification of the frozen design."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from aatc.config import FrozenModel

__all__ = ["StudyConfig", "load_config", "require_frozen", "verify_freeze"]


class Data(FrozenModel):
    """Input dataset paths and industry-count settings."""

    industries: str
    market: str
    macro: str
    etf_snapshot: str
    industry_count: PositiveInt
    data_end_french: date


class Calendar(FrozenModel):
    """Weekly decision, execution-lag, holding-window, and annualization settings."""

    decision: Literal["last_trading_day_of_week"]
    execution_lag_trading_days: Literal[1]
    holding: Literal["execution_close_to_next_execution_close"]
    annualization: PositiveInt


class PanelConfig(FrozenModel):
    """Active-industry lookback and minimum cross-section thresholds."""

    valid_lookback_days: PositiveInt
    min_active_assets: PositiveInt


class Momentum(FrozenModel):
    """Long-horizon skipped-month momentum window specification."""

    window: PositiveInt
    skip: NonNegativeInt


class MarketFeatures(FrozenModel):
    """Market return and volatility lookback windows."""

    return_window: PositiveInt
    volatility_window: PositiveInt


class Features(FrozenModel):
    """Cross-sectional, market, and HAR feature configuration."""

    return_windows: tuple[PositiveInt, PositiveInt, PositiveInt, PositiveInt]
    momentum_long: Momentum
    volatility_windows: tuple[PositiveInt, PositiveInt]
    max_lookback_days: PositiveInt
    cross_section: Literal["rank"]
    rank_ties: Literal["average"]
    market: MarketFeatures
    har_windows: tuple[PositiveInt, PositiveInt, PositiveInt]


class PublicationLags(FrozenModel):
    """Macro publication lags in calendar months."""

    tms: PositiveInt
    dfy: PositiveInt
    dp: PositiveInt


class Macro(FrozenModel):
    """Macro predictor names, lags, standardization, and truncation rules."""

    variables: tuple[Literal["tms"], Literal["dfy"], Literal["dp"]]
    publication_lag_months: PublicationLags
    standardize: Literal["fold_fixed_allowed_training_rows"]
    availability: Literal["truncate_test_end"]


class Tuning(FrozenModel):
    """Pre-1990 inner-training and validation year boundaries."""

    inner_train_last_year: int
    validation_first_year: int
    validation_last_year: int


class Years(FrozenModel):
    """Inclusive start and end calendar year bounds."""

    first_year: int
    last_year: int


class Pretest(Years):
    """Pre-test year bounds and annual-refit toggle."""

    annual_refits: bool


class Split(FrozenModel):
    """Chronological tuning, pre-test, test, and embargo boundaries."""

    first_train_year: int
    tuning: Tuning
    pretest: Pretest
    test: Years
    embargo_trading_days: NonNegativeInt


class LearningCurve(FrozenModel):
    """Training-window lengths and seed settings for learning curves."""

    sizes_years: tuple[PositiveInt, ...]
    weeks_per_year: PositiveInt
    seeds: tuple[int, ...]


class Loss(FrozenModel):
    """Objective risk aversion and transaction-cost basis-point settings."""

    lambda_: NonNegativeFloat = Field(alias="lambda")
    kappa_bps: NonNegativeFloat
    kappa_sensitivity_bps: tuple[NonNegativeFloat, ...]


class Network(FrozenModel):
    """Shared MLP hidden widths, activation, and softmax blend factor."""

    hidden: tuple[PositiveInt, ...]
    activation: Literal["tanh"]
    epsilon: float


class TunedRecipe(FrozenModel):
    """Selected learning rate, weight decay, and epoch count for a task."""

    lr: PositiveFloat | None
    weight_decay: NonNegativeFloat | None
    epochs: PositiveInt | None


class TunedA1(TunedRecipe):
    """Selected recipe for A1 including shrinkage penalty rho."""

    rho: NonNegativeFloat | None


class A1SRecipe(FrozenModel):
    """Frozen secondary-arm recipe for shrunk allocator A1-S."""

    lr: PositiveFloat
    weight_decay: NonNegativeFloat
    epochs: PositiveInt
    rho: PositiveFloat


class Tuned(FrozenModel):
    """Frozen per-task recipes populated at Freeze B."""

    A1: TunedA1
    F1: TunedRecipe
    M1: TunedRecipe
    M2: TunedRecipe
    M3: TunedRecipe
    M4: TunedRecipe
    M5a: TunedRecipe
    M5b: TunedRecipe


class Training(FrozenModel):
    """Optimizer, hyperparameter grids, seeds, and frozen recipe settings."""

    optimizer: Literal["adamw"]
    grad_clip_norm: PositiveFloat
    smooth_abs_eps: PositiveFloat
    early_stopping: Literal["validation_checkpoint"]
    dtype: Literal["float64"]
    threads_per_worker: PositiveInt
    deterministic: bool
    epochs_grid: tuple[PositiveInt, ...]
    epochs_extension: PositiveInt
    extension_tasks: tuple[str, ...]
    lr_grid: tuple[PositiveFloat, ...]
    weight_decay_grid: tuple[NonNegativeFloat, ...]
    rho_grid: tuple[NonNegativeFloat, ...]
    tuning_seeds: tuple[int, ...]
    ensemble_seeds: tuple[int, ...]
    a1s: A1SRecipe
    tuned: Tuned

    @model_validator(mode="after")
    def validate_extension(self) -> Training:
        if not self.epochs_grid or self.epochs_extension <= max(self.epochs_grid):
            raise ValueError("epochs_extension must exceed every epoch in epochs_grid")
        if len(set(self.extension_tasks)) != len(self.extension_tasks):
            raise ValueError("extension_tasks contains duplicates")
        if set(self.extension_tasks) - set(Tuned.model_fields):
            raise ValueError("extension_tasks contains an unknown tuned task")
        if "A1" in self.extension_tasks:
            raise ValueError("A1 cannot be an extension task")
        if (
            not self.rho_grid
            or self.rho_grid[0] != 0.0
            or any(not math.isfinite(rho) for rho in self.rho_grid)
            or any(a >= b for a, b in zip(self.rho_grid, self.rho_grid[1:], strict=False))
        ):
            raise ValueError("rho_grid must start at zero and be finite and strictly increasing")
        if self.a1s.epochs not in self.epochs_grid or self.a1s.rho not in self.rho_grid:
            raise ValueError("a1s epochs and rho must belong to epochs_grid and rho_grid")
        return self


class Forecaster(FrozenModel):
    """Realized-variance horizon, floor, HAR intercept, and EWMA settings."""

    horizon_trading_days: PositiveInt
    rv_normalise_to_days: PositiveInt
    variance_floor: PositiveFloat
    har_min_rows_intercept: PositiveInt
    ewma_decay: float


class Bootstrap(FrozenModel):
    """Paired stationary bootstrap block length, draws, and seed."""

    mean_block: PositiveInt
    draws: PositiveInt
    seed: int


class Inference(FrozenModel):
    """Holm families, significance level, bootstrap, and DM lag settings."""

    alpha: float
    holm_family: tuple[str, ...]
    holm_family_m: tuple[str, ...]
    holm_family_s: tuple[str, ...]
    bootstrap: Bootstrap
    untestable_p: float
    dm_lag: NonNegativeInt


class Generator(FrozenModel):
    """Synthetic control data-generating process parameters."""

    daily_vol: PositiveFloat
    planted_ic: float
    vol_persistence: float
    vol_innovation_sd: PositiveFloat
    planted_variance_share: float
    innovation_law: Literal["gaussian"]
    planting: Literal["constant_daily_drift_over_holding_window"]
    warmup_weeks: PositiveInt
    days_per_week: PositiveInt
    macro_driver_persistence: float


class Controls(FrozenModel):
    """Synthetic positive and noise control specifications and pass bars."""

    variants: tuple[str, ...]
    replicates: PositiveInt
    seed_start: int
    assets: PositiveInt
    weeks: PositiveInt
    train_weeks: PositiveInt
    test_weeks: PositiveInt
    seeds: tuple[int, ...]
    generator: Generator
    noise_allocator_max_mean_delta_ceq_se: float
    noise_forecaster_max_rejections: NonNegativeInt
    positive_min_pass_fraction: float

    @property
    def tasks(self) -> tuple[str, ...]:
        """Return the configured control tasks explicitly listed in YAML."""
        return self.variants


class TooGood(FrozenModel):
    """Hard-stop S5-2 suspicious-performance thresholds."""

    delta_sharpe_vs_equal_weight: float
    r2_oos_log_variance_vs_har: float


class ETFCheck(Years):
    """Continuity-check year bounds and ETF ticker list."""

    assets: tuple[str, ...]


class Regime(FrozenModel):
    """Macro regime indicator names and threshold rule for M3."""

    indicators: tuple[str, str]
    threshold: Literal["training_median"]


class FamilyM(FrozenModel):
    """Family M architecture, penalty, and mapping parameters."""

    turnover_penalty: NonNegativeFloat
    sharpe_epsilon: PositiveFloat
    momentum_mapping_c: float
    m5a_hidden: tuple[PositiveInt, ...]
    m5b_hidden: tuple[PositiveInt, ...]
    dropout: float
    regime: Regime


class Runtime(FrozenModel):
    """Worker-count cap and planning memory estimate."""

    max_workers: PositiveInt
    worker_peak_mib: PositiveInt


class StudyConfig(FrozenModel):
    """Top-level validated configuration for Study 5."""

    version: str
    frozen: bool
    data: Data
    calendar: Calendar
    panel: PanelConfig
    features: Features
    macro: Macro
    split: Split
    learning_curve: LearningCurve
    loss: Loss
    network: Network
    training: Training
    forecaster: Forecaster
    inference: Inference
    controls: Controls
    too_good: TooGood
    etf_check: ETFCheck
    family_m: FamilyM
    runtime: Runtime


def load_config(path: str | Path = "configs/study5.yaml") -> StudyConfig:
    """Parse the complete design, including empty Freeze A recipe slots."""
    return StudyConfig.model_validate(yaml.safe_load(Path(path).read_bytes()))


def require_frozen(config: StudyConfig) -> None:
    """Guard a real run before reading its research inputs."""
    if not config.frozen:
        raise ValueError("Study 5 real runs require a frozen configuration")


def verify_freeze(
    config_path: str | Path, protocol_path: str | Path, lock_path: str | Path
) -> dict[str, object]:
    """Verify both frozen files before a run, independent of checkout line endings."""
    lock: dict[str, object] = json.loads(Path(lock_path).read_bytes())
    for key, path in (("protocol_sha256", protocol_path), ("config_sha256", config_path)):
        digest = hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if lock.get(key) != digest:
            raise ValueError(f"lock mismatch: {key}")
    data = yaml.safe_load(Path(config_path).read_bytes().decode("utf-8"))
    tuned = data["training"].pop("tuned")
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
    if lock.get("config_without_tuned_sha256") != digest:
        raise ValueError("lock mismatch: config_without_tuned_sha256")
    tuned_canonical = json.dumps(tuned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    tuned_digest = hashlib.sha256(tuned_canonical.encode("ascii")).hexdigest()
    if "tuned_sha256" in lock and lock.get("tuned_sha256") != tuned_digest:
        raise ValueError("lock mismatch: tuned_sha256")
    freeze_a = lock["freeze_a"]
    if not isinstance(freeze_a, dict):
        raise ValueError("invalid Freeze A metadata")
    post = lock.get("post_freeze_b_amendment")
    if post is not None:
        if lock.get("freeze") != "B":
            raise ValueError("post_freeze_b_amendment is only valid for Freeze B")
        if not isinstance(post, dict) or not str(post.get("decision", "")).strip():
            raise ValueError("invalid post_freeze_b_amendment metadata")
        amendments = lock.get("amendments")
        if not isinstance(amendments, list) or not amendments:
            raise ValueError("post-Freeze-B amendment must preserve amendment history")
        if freeze_a.get("protocol_sha256") != post.get("freeze_b_protocol_sha256") or freeze_a.get(
            "config_without_tuned_sha256"
        ) != post.get("freeze_b_config_without_tuned_sha256"):
            raise ValueError("Freeze A anchor mismatch in post-Freeze-B amendment")
        if tuned_digest != post.get("freeze_b_tuned_sha256"):
            raise ValueError("training.tuned differs from Freeze B")
    else:
        if freeze_a.get("protocol_sha256") != lock["protocol_sha256"]:
            raise ValueError("the protocol differs from Freeze A")
        if freeze_a.get("config_without_tuned_sha256") != digest:
            raise ValueError("the config differs from Freeze A outside training.tuned")
    if data.get("frozen") is not True:
        raise ValueError("the locked config is not marked frozen")
    tasks = ("A1", "F1", "M1", "M2", "M3", "M4", "M5a", "M5b")
    if lock.get("freeze") == "B" and not all(
        tuned.get(task) is not None and all(v is not None for v in tuned[task].values())
        for task in tasks
    ):
        raise ValueError("Freeze B requires all tuned slots")
    if lock.get("freeze") == "A" and not all(
        value is None for slot in tuned.values() for value in slot.values()
    ):
        raise ValueError("Freeze A requires an empty tuned block")
    return lock
