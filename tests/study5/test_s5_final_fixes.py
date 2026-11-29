"""Regressions for the final Study 5 review fixes."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_s5_evaluate import make_config, make_panel
from test_s5_panel import frames, small_config
from typer.testing import CliRunner

from aatc.study5 import cli, evaluate, runs, tables
from aatc.study5.panel import build_panel_from_frames


def test_first_fold_only_rejected_before_loading_other_run():
    result = CliRunner().invoke(cli.app, ["run", "walkforward", "--first-fold-only"])
    assert result.exit_code != 0
    assert "only valid for pretest" in result.output


@pytest.mark.parametrize("passed", [False, True])
def test_receipt_exit_status(tmp_path, monkeypatch, passed):
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps({"passed": passed}), encoding="utf-8")
    monkeypatch.setattr(runs, "write_pretest_receipt", lambda: path)
    result = CliRunner().invoke(cli.app, ["pretest-receipt"])
    assert (result.exit_code == 0) is passed


def test_launcher_propagates_receipt_exit_status():
    script = Path("scripts/run_study5.ps1").read_text(encoding="utf-8")
    receipt_call = script.index("-m aatc.study5 pretest-receipt")
    assignment = script.index("$code = $LASTEXITCODE", receipt_call)
    status_call = script.index("if (-not $Status)", assignment)
    assert assignment < status_call < script.index("exit $code", status_call)


def test_receipt_requires_matching_inputs(tmp_path):
    path = tmp_path / "receipt.json"
    lock = {"config_sha256": "c", "protocol_sha256": "p"}
    path.write_text(
        json.dumps(
            {"config_hash": "c", "protocol_hash": "p", "passed": True, "input_hashes": {"x": "old"}}
        ),
        encoding="utf-8",
    )
    runs._matching_receipt(path, lock, True, {"x": "old"})
    with pytest.raises(RuntimeError, match="receipt"):
        runs._matching_receipt(path, lock, True, {"x": "new"})


def test_prevalence_does_not_use_evaluation_labels():
    config = make_config()
    panel = make_panel(config)
    rows = evaluate.make_folds(panel, config, "test")[0].eval_rows
    prob = np.full(panel.active[rows].shape, 0.5)
    before = evaluate.direction_metrics(panel, rows, prob, config)
    changed = panel.ret.copy()
    changed[rows] = 0
    after = evaluate.direction_metrics(replace(panel, ret=changed), rows, prob, config)
    assert before["prevalence"] == after["prevalence"]
    assert before["accuracy_prevalence"] != after["accuracy_prevalence"]


def test_pretest_report_ignores_poisoned_test_returns(tmp_path, monkeypatch):
    config = small_config()
    split = config.split.model_copy(
        update={"pretest": config.split.pretest.model_copy(update={"last_year": 2024})}
    )
    config = config.model_copy(update={"split": split})
    industry, market, macro = frames()
    future = pd.bdate_range("2025-01-01", periods=15)
    industry = pd.concat([industry, pd.DataFrame(np.inf, index=future, columns=industry.columns)])
    market = pd.concat([market, pd.DataFrame({"Mkt-RF": 0.0, "RF": 0.0}, index=future)])
    monkeypatch.setattr(tables, "verify_freeze", lambda *args: {})
    monkeypatch.setattr(tables, "load_config", lambda *args: config)
    monkeypatch.setattr(tables, "require_frozen", lambda *args: None)
    monkeypatch.setattr(tables, "validate_consumed_runs", lambda *args, **kwargs: {})
    monkeypatch.setattr(tables.provenance, "lock_sha256", lambda *args: "synthetic")
    monkeypatch.setattr(
        tables,
        "build_panel",
        lambda cfg, root, phase: build_panel_from_frames(industry, market, macro, cfg, phase=phase),
    )

    def evaluate_stub(*args, phase, **kwargs):
        return {"phase": phase, "family_m": {}}

    monkeypatch.setattr(tables, "evaluate_all", evaluate_stub)
    monkeypatch.setattr(tables, "write_tables", lambda *args, **kwargs: [])
    assert tables.run_evaluation(tmp_path, phase="pretest", excluded=[]) == {
        "phase": "pretest",
        "family_m": {},
    }
    with pytest.raises(ValueError, match="non-finite"):
        build_panel_from_frames(industry, market, macro, config, phase="test")


@pytest.mark.parametrize("kind", ["json", "csv"])
def test_atomic_table_write_preserves_previous_file(tmp_path, monkeypatch, kind):
    path = tmp_path / f"table.{kind}"
    path.write_text("original", encoding="utf-8")

    def fail(*args):
        raise OSError("simulated failure")

    monkeypatch.setattr(tables.os, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        if kind == "json":
            tables._write_json(path, {"x": 1})
        else:
            tables._write_csv(path, [{"x": 1}])
    assert path.read_text(encoding="utf-8") == "original"
    assert list(tmp_path.iterdir()) == [path]


def test_etf_common_calendar_clipped_and_gap_rejected(monkeypatch, tmp_path):
    config = make_config()
    dates = pd.bdate_range("2021-01-01", "2022-12-30")
    market_dates = dates[:-20]
    market = pd.DataFrame({"RF": 0.0, "Mkt-RF": 0.0}, index=market_dates)
    monkeypatch.setattr(evaluate, "load_snapshot", lambda path: object())
    monkeypatch.setattr(evaluate, "close_to_close", lambda frame: pd.Series(0.0, index=dates))

    class Snapshot:
        def frame(self, asset):
            return None

    monkeypatch.setattr(evaluate, "load_snapshot", lambda path: Snapshot())
    monkeypatch.setattr(evaluate, "load_inputs", lambda *args: (None, market, None))

    def build(daily, market_, macro, config):
        assert daily.index.equals(market_.index)
        assert daily.index.max() == market_dates.max()
        return SimpleNamespace(
            year=np.array([config.etf_check.first_year]),
            exit_day=np.array([0]),
            calendar=np.array(["2021-01-04"], dtype="datetime64[ns]"),
        )

    monkeypatch.setattr(evaluate, "build_panel_from_frames", build)
    monkeypatch.setattr(evaluate, "etf_continuity", lambda *args, **kwargs: [{"model": "A1"}])
    result = evaluate.run_etf_continuity(tmp_path, config, object())
    assert result[0]["weeks_dropped_after_common_coverage"] > 0
    market = market.drop(market.index[10])
    with pytest.raises(ValueError, match="interior gap"):
        evaluate.run_etf_continuity(tmp_path, config, object())


def test_etf_continuity_keeps_december_week_settling_next_year(monkeypatch, tmp_path):
    base_cfg = make_config()
    config = base_cfg.model_copy(
        update={
            "etf_check": base_cfg.etf_check.model_copy(
                update={"last_year": base_cfg.split.test.last_year}
            )
        }
    )
    dates = pd.bdate_range("2021-01-01", "2023-01-20")
    market = pd.DataFrame({"RF": 0.0, "Mkt-RF": 0.0}, index=dates)
    months = pd.date_range("2020-01-31", "2023-01-31", freq="ME")
    macro = pd.DataFrame(0.0, index=months, columns=["tms", "dfy", "dp"])

    class Snapshot:
        def frame(self, asset):
            return None

    monkeypatch.setattr(evaluate, "load_snapshot", lambda path: Snapshot())
    monkeypatch.setattr(evaluate, "close_to_close", lambda frame: pd.Series(0.0, index=dates))
    monkeypatch.setattr(evaluate, "load_inputs", lambda *args: (None, market, macro))
    seen_panels = []

    def capture_continuity(_cfg, _ind, etf_panel, _wf, *, expected_stamp=None):
        seen_panels.append(etf_panel)
        return [{"model": "A1"}]

    monkeypatch.setattr(evaluate, "etf_continuity", capture_continuity)
    result = evaluate.run_etf_continuity(tmp_path, config, object())
    etf_panel = seen_panels[0]
    assert result[0]["weeks_dropped_after_common_coverage"] == 0
    assert int(etf_panel.year.max()) == config.etf_check.last_year
    assert result[0]["last_holding_exit"] > f"{config.etf_check.last_year}-12-31"
