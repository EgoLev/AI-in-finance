"""Hand cases for D-067 diagnostic helpers; no production execution or real-data policy fits."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aatc.config import load_protocol
from aatc.study2.inputs import draft, prepare

pytestmark = pytest.mark.unit


@pytest.fixture
def diagnostic():
    spec = importlib.util.spec_from_file_location(
        "a1a_diagnostic", "scripts/study2_diagnose_a1a.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gate_classification_refuses_other_gates(diagnostic):
    with pytest.raises(PermissionError):
        diagnostic.implicated_policies(dict(reason="failed control", passed=False))
    with pytest.raises(ValueError):
        diagnostic.implicated_policies(dict(reason="hard stop 4", passed=True))
    record = dict(
        reason="hard stop 4; withheld",
        passed=False,
        suspicious={
            "mlp-1::CEQ-placebo-percentile": 100.0,
            "mlp::CEQ-placebo-percentile": 99.8,
            "mlp-1::Sharpe-placebo-percentile": 99.9,
        },
    )
    assert diagnostic.implicated_policies(record) == ["mlp", "mlp-1"]


def test_byte_identity_binds_dtype_shape_and_signed_zero(diagnostic):
    a = np.array([0.0, 1.0])
    assert diagnostic.bit_equal(a, a.copy())
    assert not diagnostic.bit_equal(a, np.array([-0.0, 1.0]))
    assert not diagnostic.bit_equal(a, a.astype(np.float32))
    assert not diagnostic.bit_equal(a, a.reshape(1, 2))
    assert diagnostic.array_digest(a) != diagnostic.array_digest(a.reshape(1, 2))


def test_poison_strictly_after_cutoff_changes_all_numeric_fields(diagnostic):
    dates = pd.date_range("2012-12-30", periods=4)
    frame = pd.DataFrame(
        {
            "Close": [1.0, 2.0, 3.0, 4.0],
            "Dividends": [0.0] * 4,
            "Volume": [10, 20, 30, 40],
            "Stock Splits": [0.0] * 4,
        },
        index=dates,
    )
    original = frame.copy(deep=True)
    changed, counts = diagnostic.poison_after({"SPY": frame}, dates[1])
    # Two future rows times four numeric columns, including originally-zero fields.
    assert counts == {"SPY": 8}
    pd.testing.assert_frame_equal(frame, original)
    pd.testing.assert_frame_equal(changed["SPY"].iloc[:2], original.iloc[:2])
    assert (changed["SPY"].iloc[2:].to_numpy() != original.iloc[2:].to_numpy()).all()
    assert changed["SPY"].index.equals(dates)
    second, _ = diagnostic.poison_after({"SPY": frame}, dates[1])
    pd.testing.assert_frame_equal(changed["SPY"], second["SPY"])


def test_training_comparison_aggregates_every_verdict(diagnostic):
    clean = {"x": np.array([1.0, 2.0]), "r": np.array([0.0, 1.0])}
    assert diagnostic.compare_training(clean, clean)["passed"]
    poisoned = {**clean, "r": np.array([0.0, 2.0])}
    result = diagnostic.compare_training(clean, poisoned)
    assert not result["passed"]
    assert result["verdicts"] == {"x": True, "r": False}
    assert result["clean_sha256"]["r"] != result["poisoned_sha256"]["r"]
    with pytest.raises(ValueError):
        diagnostic.compare_training(clean, {"x": clean["x"]})


def test_timing_rejects_future_input_fitted_quote_label_and_wrong_open(diagnostic):
    dates = pd.bdate_range("2020-01-02", periods=7)
    args = [dates, dates[3], dates[4], dates[5], dates[:4], dates[2], dates[2]]
    diagnostic.require_decision_timing(*args)
    for position, value in ((4, dates[:5]), (5, dates[4]), (6, dates[4]), (2, dates[5])):
        invalid = list(args)
        invalid[position] = value
        with pytest.raises(ValueError):
            diagnostic.require_decision_timing(*invalid)


def test_exposure_uses_decision_targets_and_hand_checked_benchmarks(diagnostic):
    # First week A=SPY; second week B=IEF, giving average targets (.5,.5,0,0).
    a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    q = np.tile(np.eye(4)[:3], (2, 1, 1))
    result = diagnostic.exposure_summary(a, q)
    assert result["mean_sleeve_weights"] == [0.5, 0.5, 0.0]
    assert result["mean_asset_weights"] == [0.5, 0.5, 0.0, 0.0]
    assert result["asset_difference_vs_SPY"] == [-0.5, 0.5, 0.0, 0.0]
    assert result["asset_difference_vs_60_40"] == pytest.approx([-0.1, 0.1, 0.0, 0.0])


def test_prefix_timing_checks_all_inputs_on_synthetic_market(diagnostic, synthetic_market):
    config = load_protocol()
    market = synthetic_market(321)
    frames = {t: f.copy() for t, f in market._frames.items()}
    until = pd.Timestamp("2012-01-10")
    prepared = prepare(
        frames, config, draft(Path.cwd()), "A1a", until=until, fit_end=pd.Timestamp("2010-12-31")
    )
    frames = {t: f.loc[:until].copy() for t, f in frames.items()}
    timing = diagnostic.check_timing(frames, prepared, 2011, config)
    assert timing["passed"], timing["failures"]
    assert timing["decisions_checked"] > 40
    assert timing["feature_columns"] == 35


def test_irx_quote_age_and_values_ignore_later_quotes():
    spec = importlib.util.spec_from_file_location(
        "d067_quote_check", "scripts/study2_d067_causal_supplement.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = pd.Series(
        [1.0, 2.0, 999.0], index=pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-06"])
    )
    dates = pd.to_datetime(["2020-01-02", "2020-01-03"])
    assert module.known_quote_check(source, dates, np.array([1.0, 2.0]))["passed"]
    assert not module.known_quote_check(source, dates, np.array([1.0, 999.0]))["passed"]
    with pytest.raises(ValueError):
        module.known_quote_check(source, pd.to_datetime(["2019-12-31"]), np.array([0.0]))


def test_handoff_retains_completed_fold_and_rejects_partial_checkpoint(diagnostic, tmp_path):
    path = tmp_path / "fold-2013.json"
    states = [
        {"unit": f"2013-{model}-{seed}"} for model in ("mlp", "transformer") for seed in range(5)
    ]
    value = dict(year=2013, states=states, poisoning_passed=False)
    path.write_text(json.dumps(value), encoding="utf-8")
    assert diagnostic.checkpoint_results(tmp_path, [2013, 2014]) == [value]
    path.write_text(json.dumps({**value, "states": states[:-1]}), encoding="utf-8")
    with pytest.raises(ValueError):
        diagnostic.checkpoint_results(tmp_path, [2013, 2014])


def test_handoff_source_guard_allows_only_orchestration_changes(diagnostic):
    raw = Path("scripts/study2_diagnose_a1a.py").read_text("utf-8")
    before = diagnostic.numerical_source_digest(raw)
    assert (
        diagnostic.numerical_source_digest(
            raw.replace(
                'parser.add_argument("--resume-diagnostics", action="store_true")',
                'parser.add_argument("--other-execution-flag", action="store_true")',
            )
        )
        == before
    )
    assert (
        diagnostic.numerical_source_digest(
            raw.replace("POISON_SEED = 12345", "POISON_SEED = 99999")
        )
        != before
    )
