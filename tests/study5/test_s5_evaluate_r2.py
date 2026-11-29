"""Regression tests for evaluation gates and the ETF continuity check."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_s5_evaluate import make_config, make_panel, tilt

from aatc.study5 import evaluate as ev
from aatc.study5.models import Allocator
from aatc.study5.units import Unit, UnitStore


@pytest.fixture(scope="module")
def world():
    config = make_config()
    return config, make_panel(config)


@pytest.mark.parametrize("planted", [False, True])
@pytest.mark.parametrize("task,other", [("A1", "A1S"), ("A1S", "A1")])
def test_pretest_gate(world, tmp_path, monkeypatch, planted, task, other):
    config, panel = world
    lock = {"config_sha256": "config", "protocol_sha256": "protocol"}
    monkeypatch.setattr(ev, "verify_freeze", lambda *args: lock)
    monkeypatch.setattr(ev, "load_config", lambda *args: config)
    monkeypatch.setattr(ev, "require_frozen", lambda *args: None)
    monkeypatch.setattr(ev, "load_inputs", lambda *args: (None, None, None))
    monkeypatch.setattr(ev, "build_panel_from_frames", lambda *args, **kwargs: panel)
    from aatc.study5 import runs, tables

    monkeypatch.setattr(
        tables, "load_excluded", lambda *args: frozenset({*ev.FAMILY_M, "F1", other})
    )
    rows = ev.make_folds(panel, config, "pretest")[0].eval_rows
    weights = tilt(panel.ret[rows], 100.0) if planted else ev.b0_weights(panel, rows)
    folder = tmp_path / "results/study5/runs/pretest"
    store = UnitStore(folder)
    for unit in runs.pretest_units(config, {*ev.FAMILY_M, "F1", other}):
        store.write(
            unit,
            {"rows": rows, "weights": weights},
            {
                "eval_missing": 0,
                "eval_active_min": config.data.industry_count,
                "eval_active_max": config.data.industry_count,
            },
        )
    (folder / "manifest.json").write_bytes(b"{}")
    session = folder / "sessions" / "s1"
    session.mkdir(parents=True)
    (session / "start.json").write_bytes(
        json.dumps({"time": "2026-01-01", "dirty": False}).encode("utf-8")
    )
    (session / "end.json").write_bytes(json.dumps({"reason": "completed"}).encode("utf-8"))
    result = ev.pretest_check(tmp_path)
    assert result["passed"] is not planted
    assert any("S5-2" in stop for stop in result["hard_stops"]) is planted
    assert result["config_hash"] == "config"


def test_etf_saved_state_and_tables(world, tmp_path):
    config, panel = world
    config = config.model_copy(
        update={"etf_check": config.etf_check.model_copy(update={"last_year": 2022})}
    )
    etf = replace(
        panel,
        industries=tuple(config.etf_check.assets),
        active=panel.active[:, :4],
        ret=panel.ret[:, :4],
        x_asset=panel.x_asset[:, :4],
        missing_count=panel.missing_count[:, :4],
        har_raw=panel.har_raw[:, :4],
        rv=panel.rv[:, :4],
        daily_returns=panel.daily_returns[:, :4],
    )
    model = Allocator(ev.variant_spec(config, "A1", panel.x_asset.shape[-1] + 5))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)
    arrays = {f"state__{key}": value.detach().numpy() for key, value in model.state_dict().items()}
    store = UnitStore(tmp_path)
    for seed in config.training.ensemble_seeds:
        store.write(Unit("A1", 2022, "all", seed), arrays, {})
    result = ev.etf_continuity(config, panel, etf, tmp_path)
    assert [row["model"] for row in result] == ["A1", "B0", "60/40"]
    fold = ev.make_folds(panel, config, "test")[-1]
    rows = np.flatnonzero(etf.year == 2022)
    x = ev.alloc_inputs(etf, rows, ev.fit_stats(panel, fold.train_rows))
    expected = model.weights(x, ev.active_mask(etf, rows)).detach().numpy()
    expected_path = ev.build_paths(etf, config, rows, {"A1": expected})["A1"]
    assert result[0]["ceq"] == pytest.approx(ev.ceq_of(config, expected_path.net), abs=1e-12)
    assert not np.allclose(expected, ev.b0_weights(etf, rows), atol=1e-8)
    assert result[0]["label"] == "continuity check, period previously observed"


def test_m3_excluded_a1_is_blank(world):
    config, panel = world
    rows = ev.make_folds(panel, config, "test")[0].eval_rows
    weights = ev.b0_weights(panel, rows)
    paths = ev.build_paths(panel, config, rows, {"M3": weights})
    result = ev.family_m(panel, config, rows, paths, {}, {"A1"})
    assert all(np.isnan(row["ceq_A1"]) for row in result["m3_regimes"])


def test_m4_probabilities_in_family_and_tables(world, tmp_path):
    from aatc.study5 import tables

    config, panel = world
    rows = ev.make_folds(panel, config, "test")[0].eval_rows
    labels = ev.direction_labels(panel, rows).numpy()
    probs = np.where(labels > 0, 0.9, 0.1)
    out = ev.TaskOutputs(
        "M4", (2021,), (0,), rows, np.full(len(rows), 2021), None, None, None, probs, {}
    )
    paths = ev.build_paths(panel, config, rows, {})
    result = ev.family_m(panel, config, rows, paths, {"M4": out}, {"A1"})
    assert result["m4"]["brier"] == pytest.approx(0.01)
    assert result["m4"]["accuracy"] == 1
    assert result["m4"]["auc"] == 1
    assert result["m4"]["auc_prevalence"] == 0.5
    written = []
    tables._emit(tmp_path, "family_m", result, written)
    assert '"brier_prevalence"' in (tmp_path / "family_m.json").read_text(encoding="utf-8")
