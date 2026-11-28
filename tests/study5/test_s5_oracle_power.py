"""Unit tests for the D-118 synthetic oracle power calibration script and evidence."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from aatc.study5.config import load_config

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "study5_oracle_power.py"
EVIDENCE = ROOT / "docs" / "study5" / "oracle-power-D118.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("study5_oracle_power", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_simplex_projection_and_binomial_identities() -> None:
    mod = _load_module()
    rng = np.random.default_rng(7)
    raw = rng.normal(scale=3.0, size=(25, 10))
    projected = mod.project_simplex(raw)
    assert np.all(projected >= 0.0)
    np.testing.assert_allclose(projected.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
    # Projection is idempotent on the simplex.
    np.testing.assert_allclose(mod.project_simplex(projected), projected, atol=1e-12, rtol=0.0)
    assert mod.binomial_tail(20, 16, 1.0) == pytest.approx(1.0)
    assert mod.binomial_tail(20, 16, 0.0) == pytest.approx(0.0)
    assert mod.binomial_tail(20, 16, 0.5) < 0.01


def test_tiny_oracle_power_is_deterministic_and_synthetic_only() -> None:
    mod = _load_module()
    cfg = load_config(ROOT / "configs" / "study5.yaml")
    tiny = cfg.model_copy(
        update={
            "controls": cfg.controls.model_copy(
                update={
                    "assets": 6,
                    "weeks": 90,
                    "train_weeks": 60,
                    "test_weeks": 30,
                    "replicates": 2,
                    "generator": cfg.controls.generator.model_copy(update={"warmup_weeks": 30}),
                }
            ),
            "inference": cfg.inference.model_copy(
                update={"bootstrap": cfg.inference.bootstrap.model_copy(update={"draws": 100})}
            ),
            "split": cfg.split.model_copy(update={"embargo_trading_days": 10}),
        }
    )
    first = mod.run_oracle_power(tiny, (0.05, 0.10), replicates=2)
    second = mod.run_oracle_power(tiny, (0.05, 0.10), replicates=2)
    assert first == second
    assert first["real_data_used"] is False


def test_committed_d118_oracle_evidence_supports_ic_010() -> None:
    assert EVIDENCE.exists(), "oracle power evidence JSON must be committed"
    raw = EVIDENCE.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    data = json.loads(raw.decode("utf-8"))
    assert data["real_data_used"] is False
    assert data["replicates"] == 100
    assert data["control_replicates"] == 20
    low = data["results"]["0.05"]["all_replicates"]["exact_ceq_simplex"]
    high = data["results"]["0.10"]["all_replicates"]["exact_ceq_simplex"]
    assert low["pass_rate"] < 0.80
    assert low["p_pass_16_of_20"] < 0.10
    assert high["pass_rate"] >= 0.95
    assert high["p_pass_16_of_20"] >= 0.99
