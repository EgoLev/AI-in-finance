"""Registered directions, descriptive pre-test labels and fixed ladder positions."""

import json

import pytest
from test_s5_evaluate import make_config, make_panel, put
from test_s5_family_l import _small_l_config

from aatc.study5 import evaluate as ev
from aatc.study5 import tables
from aatc.study5.family_l import seeds_for_family_l

pytestmark = pytest.mark.unit


def test_family_l_reports_only_registered_direction():
    config = make_config()
    panel = make_panel(config)
    rows = ev.make_folds(panel, config, "test")[0].eval_rows
    weights = ev.b0_weights(panel, rows)
    paths = ev.build_paths(panel, config, rows, dict.fromkeys(("A1", "L1", "L2", "L3"), weights))
    result = ev.family_l_inference(
        config,
        _small_l_config().inference.holm_family_l,
        paths,
        panel.rf[rows],
        ev.bootstrap_for(config, len(rows)),
    )
    assert len(result["tests"]) == 6
    assert all("p_worse" not in row for row in result["tests"])


def test_pretest_suppresses_rejection_labels_in_every_family(tmp_path):
    config = make_config()
    panel = make_panel(config)
    l_cfg = _small_l_config()
    for fold in ev.make_folds(panel, config, "pretest"):
        rows = fold.eval_rows
        weights = ev.b0_weights(panel, rows)
        for task in ("A1", "A1S", "B2", *ev.FAMILY_M, *l_cfg.tasks):
            seeds = (
                seeds_for_family_l(l_cfg, task, tuning=False)
                if task in l_cfg.tasks
                else ((0,) if task == "B2" else config.training.ensemble_seeds)
            )
            for seed in seeds:
                put(tmp_path, "pretest", task, fold.year, "all", seed, rows, weights=weights)
        for seed in config.training.ensemble_seeds:
            put(
                tmp_path,
                "pretest",
                "F1",
                fold.year,
                "all",
                seed,
                rows,
                h_har=panel.rv[rows] * 1.1,
                h_net=panel.rv[rows] * 1.05,
            )
    result = ev.evaluate_all(config, panel, tmp_path, phase="pretest", l_config=l_cfg)

    def rejection_labels(value):
        if isinstance(value, dict):
            return "reject" in value or any(rejection_labels(v) for v in value.values())
        if isinstance(value, list):
            return any(rejection_labels(v) for v in value)
        return False

    for family in ("primary_holm", "family_m", "secondary", "family_l"):
        assert not rejection_labels(result[family]), family
    # Exercise serialization independently of the synthetic fixture's too-good gate.
    result["hard_stops"]["s5_2"]["ok"] = True
    tables.write_tables(result, tmp_path / "report")
    summary = json.loads((tmp_path / "report" / "summary.json").read_bytes())
    assert summary["inference_status"] == result["inference_status"] == "descriptive pre-test only"


def test_ladder_exclusions_keep_fixed_positions_and_empty_metrics():
    rows = [
        {"path": path, "ceq": 0.1, "sharpe": 0.2}
        for path, _ in ev.LADDER_ORDER
        if path not in ("L2", "A1")
    ]
    result = ev.ladder_summary(rows)
    assert [row["path"] for row in result] == [path for path, _ in ev.LADDER_ORDER]
    for rank, row in enumerate(result, 1):
        assert row["ladder_rank"] == rank
        if row["path"] in ("L2", "A1"):
            assert row["status"] == "excluded"
            assert row["ceq"] is None and row["sharpe"] is None


@pytest.mark.parametrize("reverse", [False, True])
def test_excluded_ladder_rows_keep_metric_column_order(reverse):
    metrics = ["weeks", "sharpe", "ceq", "mean_turnover", "total_costs", "max_drawdown"]
    if reverse:
        metrics.reverse()
    rows = [{"path": "B0", **dict.fromkeys(metrics, 0.1)}]
    for row in ev.ladder_summary(rows):
        assert [key for key in row if key in metrics] == metrics
