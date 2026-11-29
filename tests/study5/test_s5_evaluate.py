"""Evaluation of finished runs on a small synthetic panel with synthetic unit files."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import torch
from reference.loop_simulator import loop_simulate
from test_s5_panel import small_config

from aatc.evaluation.metrics import path_metrics
from aatc.study5 import evaluate as ev
from aatc.study5 import inference, losses, provenance, tables
from aatc.study5 import runs as run_plans
from aatc.study5.config import StudyConfig
from aatc.study5.folds import fit_stats, make_folds
from aatc.study5.panel import Panel, build_panel_from_frames
from aatc.study5.runner import _package_versions, family_l_env_lock_sha256
from aatc.study5.simulator import get_simulator
from aatc.study5.tables import _plain, summary_of, write_tables
from aatc.study5.units import Unit, UnitStore

pytestmark = pytest.mark.unit

N = 6
TEST_YEARS = (2021, 2022)
LC_SIZES = ("1", "2")
GIT_SHA = "a" * 40
CORE_LOCK = {"config_sha256": "c", "protocol_sha256": "p"}


def write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def write_evaluation_provenance(root, config, excluded=(), *, l_config=None, l_lock=None):
    """Stamp synthetic payloads and supply launcher-shaped manifests, sessions and receipts."""
    write_json(root / "configs" / "study5.lock", CORE_LOCK)
    inputs = {}
    for name in (config.data.industries, config.data.market, config.data.macro):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode("utf-8"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs[str(name)] = digest
        manifest = path.with_name("manifest.json")
        data = json.loads(manifest.read_bytes()) if manifest.exists() else {"files": {}}
        data["files"][path.name] = {"sha256": digest}
        write_json(manifest, data)
    lock_hash = provenance.lock_sha256(root)
    dual = {}
    if l_lock is not None:
        dual = run_plans._dual_lock_binding(root, CORE_LOCK, l_lock)
    run_root = root / tables.RUN_ROOT
    plans = {
        "pretest": run_plans.pretest_units(config, excluded, l_config=l_config),
        "walkforward": run_plans.walkforward_units(config, excluded, l_config=l_config),
        "forecaster": run_plans.forecaster_units(config, excluded),
        "learning_curve": run_plans.learning_curve_units(config, excluded),
    }
    for name, plan in plans.items():
        if not plan:
            continue
        directory = run_root / name
        extra = dual if name in ("pretest", "walkforward") else {}
        stamp = {"git_sha": GIT_SHA, "lock_sha256": extra.get("combined_lock_sha256", lock_hash)}
        store = UnitStore(directory)
        for unit in plan:
            path = directory / unit.relative_path
            if path.exists():
                arrays, meta = store.read(unit)
                removed = path.with_name(f".removed-{uuid4().hex}.npz")
                path.rename(removed)
                removed.unlink()
            else:
                arrays, meta = {"rows": np.array([0])}, {}
            store.write(
                unit,
                arrays,
                {
                    **meta,
                    **stamp,
                    "eval_missing": 0,
                    "eval_active_min": config.data.industry_count,
                    "eval_active_max": config.data.industry_count,
                },
            )
        binding = {
            "config_hash": CORE_LOCK["config_sha256"],
            "protocol_hash": CORE_LOCK["protocol_sha256"],
            "input_hashes": inputs,
            **stamp,
            **extra,
        }
        manifest = directory / "manifest.json"
        write_json(
            manifest,
            {
                **binding,
                "dirty": False,
                "scratch": False,
                "packages": _package_versions() if extra else {},
                "family_l_env_lock_sha256": family_l_env_lock_sha256(root),
            },
        )
        session = directory / "sessions" / "a"
        write_json(session / "start.json", {"time": "2020-01-01", "dirty": False})
        write_json(session / "end.json", {"reason": "completed"})
        write_json(
            directory / "completion.json", {**stamp, "dirty": False, "total_units": len(plan)}
        )
        if name == "pretest":
            write_json(
                directory / "receipt.json",
                {
                    **binding,
                    "passed": True,
                    "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                },
            )


def make_config() -> StudyConfig:
    data = small_config().model_dump()
    data["data"]["industry_count"] = N
    data["split"] = {
        "first_train_year": 2015,
        "embargo_trading_days": 10,
        "tuning": {
            "inner_train_last_year": 2017,
            "validation_first_year": 2018,
            "validation_last_year": 2019,
        },
        "pretest": {"first_year": 2020, "last_year": 2020, "annual_refits": True},
        "test": {"first_year": 2021, "last_year": 2022},
    }
    data["learning_curve"] = {"sizes_years": [1, 2], "weeks_per_year": 20, "seeds": [0, 1]}
    data["training"]["ensemble_seeds"] = [0, 1]
    data["training"]["tuning_seeds"] = [0, 1]
    data["training"]["tuned"]["M5a"] = {"lr": 0.003, "weight_decay": 0.0001, "epochs": 100}
    data["inference"]["bootstrap"] = {"mean_block": 4, "draws": 400, "seed": 12345}
    data["inference"]["dm_lag"] = 2
    data["loss"]["kappa_sensitivity_bps"] = [0, 5, 10]
    data["etf_check"]["first_year"] = 2022
    return StudyConfig.model_validate(data)


def make_panel(config: StudyConfig) -> Panel:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2015-01-01", "2023-03-31")
    industries = pd.DataFrame(
        rng.normal(0.0004, 0.01, (len(dates), N)), index=dates, columns=list("ABCDEF")
    )
    market = pd.DataFrame(
        {"Mkt-RF": rng.normal(0.0003, 0.008, len(dates)), "RF": 0.00005}, index=dates
    )
    macro = pd.DataFrame(
        rng.normal(size=(112, 3)),
        index=pd.date_range("2014-01-31", periods=112, freq="ME"),
        columns=["tms", "dfy", "dp"],
    )
    return build_panel_from_frames(industries, market, macro, config)


@pytest.fixture(scope="module")
def world() -> tuple[StudyConfig, Panel]:
    config = make_config()
    return config, make_panel(config)


def eval_rows(panel: Panel, config: StudyConfig) -> dict[int, np.ndarray]:
    return {f.year: f.eval_rows.astype(np.int64) for f in make_folds(panel, config, "test")}


def tilt(signal: np.ndarray, k: float) -> np.ndarray:
    z = k * signal
    w = np.exp(z - z.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def put(
    root: Path, run: str, task: str, year: int, size: str, seed: int, rows: np.ndarray, **arrays
) -> None:
    arrays["rows"] = rows
    arrays.setdefault("train_value", np.array([0.25 + seed]))
    UnitStore(root / run).write(Unit(task, year, size, seed), arrays, {"synthetic": True})


def build_runs(
    root: Path, config: StudyConfig, panel: Panel, *, skip: tuple[str, ...] = (), reverse=False
) -> None:
    """A1 tilts toward realised returns (a planted look-ahead signal, synthetic only)."""
    rows_by_year = eval_rows(panel, config)
    years = list(TEST_YEARS)[::-1] if reverse else list(TEST_YEARS)
    seeds = [1, 0] if reverse else [0, 1]
    tilts = {"A1": 100.0, "M1": 90.0, "M2": 80.0, "M3": 70.0, "M4": 60.0, "M5a": 50.0, "M5b": 40.0}
    tilts["A1S"] = 35.0
    for year in years:
        rows = rows_by_year[year]
        ret = panel.ret[rows]
        har_forecast = np.full(ret.shape, panel.rv.mean())
        rv = panel.rv[rows]
        noise = np.random.default_rng(year).normal(size=ret.shape)
        for seed in seeds:
            for task, k in tilts.items():
                if task in skip:
                    continue
                w = tilt(ret, k * (1 + 0.01 * seed))
                put(root, "walkforward", task, year, "all", seed, rows, weights=w)
            put(root, "walkforward", "B2", year, "all", seed, rows, weights=tilt(noise, 0.02))
            put(
                root,
                "forecaster",
                "F1",
                year,
                "all",
                seed,
                rows,
                h_har=har_forecast,
                h_net=har_forecast ** (1 - 0.9) * rv**0.9 * (1 + 0.01 * seed),
            )
            for j, size in enumerate(LC_SIZES):
                if "A1" not in skip:
                    put(
                        root,
                        "learning_curve",
                        "A1",
                        year,
                        size,
                        seed,
                        rows,
                        weights=tilt(ret, 20.0 + 30 * j),
                    )
                e = 0.2 * (j + 1)
                put(
                    root,
                    "learning_curve",
                    "F1",
                    year,
                    size,
                    seed,
                    rows,
                    h_har=har_forecast,
                    h_net=har_forecast ** (1 - e) * rv**e,
                )


# ---------------------------------------------------------------------------------------------
# paths and loading


def test_path_equals_loop_reference_and_charges_boundary(world) -> None:
    config, panel = world
    rows_by_year = eval_rows(panel, config)
    rows = np.concatenate([rows_by_year[y] for y in TEST_YEARS])
    rng = np.random.default_rng(1)
    w = tilt(rng.normal(size=(len(rows), N)), 0.5)
    kappa = ev.kappa_of(config)
    sim = ev.path(panel, w, rows, get_simulator(N), kappa)
    expected = loop_simulate(w, panel.ret[rows], kappa)
    for field in ("net_returns", "gross_returns", "turnover", "costs", "pre_trade_weights"):
        np.testing.assert_allclose(getattr(sim, field).numpy(), expected[field], atol=1e-12, rtol=0)
    # the first week of the second fold starts from drifted weights, not from p~ = p
    start = len(rows_by_year[TEST_YEARS[0]])
    assert sim.turnover[start] > 0
    separate = ev.path(panel, w[start:], rows[start:], get_simulator(N), kappa)
    assert separate.turnover[0] == 0
    assert kappa == pytest.approx(config.loss.kappa_bps * 1e-4)


def test_path_rejects_inactive_weight_and_bad_rows(world) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021][:5]
    active = panel.active.copy()
    active[rows[2], 5] = False
    other = replace(panel, active=active)
    w = np.full((5, N), 1 / N)
    with pytest.raises(ValueError, match="inactive"):
        ev.path(other, w, rows, get_simulator(N), 0.0)
    with pytest.raises(ValueError, match="increasing"):
        ev.path(panel, w, rows[::-1].copy(), get_simulator(N), 0.0)


def test_inactive_industries_are_charged_as_turnover(world) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021][:4]
    active = panel.active.copy()
    active[rows[2:], 5] = False
    other = replace(panel, active=active)
    w = ev.b0_weights(other, rows)
    assert np.all(w[2:, 5] == 0) and np.allclose(w.sum(axis=1), 1)
    sim = ev.path(other, w, rows, get_simulator(N), 0.001)
    assert sim.turnover[2] > 0.25  # the dropped industry held about 1/6


def test_ensemble_means_and_seed_zero_for_static(world, tmp_path) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021]
    rng = np.random.default_rng(0)
    ws = [tilt(rng.normal(size=(len(rows), N)), 1.0) for _ in range(3)]
    hs = [np.exp(rng.normal(-8, 0.3, size=(len(rows), N))) for _ in range(3)]
    har_h = np.exp(rng.normal(-8, 0.3, size=(len(rows), N)))
    for s in range(3):
        put(tmp_path, "r", "A1", 2021, "all", s, rows, weights=ws[s])
        put(tmp_path, "r", "B2", 2021, "all", s, rows, weights=ws[s])
        put(tmp_path, "r", "F1", 2021, "all", s, rows, h_har=har_h, h_net=hs[s])
    a1 = ev.load_task(tmp_path / "r", "A1", [2021], [2, 0, 1])
    np.testing.assert_allclose(a1.weights, np.mean(ws, axis=0), atol=1e-15, rtol=0)
    assert a1.seeds == (0, 1, 2)
    np.testing.assert_array_equal(a1.rows, rows)
    b2 = ev.load_task(tmp_path / "r", "B2", [2021], [0, 1, 2])
    np.testing.assert_array_equal(b2.weights, ws[0])
    f1 = ev.load_task(tmp_path / "r", "F1", [2021], [0, 1, 2])
    np.testing.assert_allclose(f1.h_net, np.exp(np.mean(np.log(hs), axis=0)), rtol=1e-13, atol=0)
    np.testing.assert_array_equal(f1.h_har, har_h)


def test_load_task_rejects_overlap_and_seed_row_mismatch(world, tmp_path) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021]
    w = tilt(np.zeros((len(rows), N)), 1.0)
    put(tmp_path, "r", "A1", 2021, "all", 0, rows, weights=w)
    put(tmp_path, "r", "A1", 2022, "all", 0, rows, weights=w)  # same rows in two folds
    with pytest.raises(ValueError, match="chronological"):
        ev.load_task(tmp_path / "r", "A1", [2021, 2022], [0])
    put(tmp_path, "r", "A1", 2021, "all", 1, rows[:-1], weights=w[:-1])
    with pytest.raises(ValueError, match="disagree"):
        ev.load_task(tmp_path / "r", "A1", [2021], [0, 1])


# ---------------------------------------------------------------------------------------------
# H1 to H4


def test_h1_planted_vs_no_signal(world) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    rf = panel.rf[rows]
    idx = ev.bootstrap_for(config, len(rows))
    planted = ev.build_paths(panel, config, rows, {"A": tilt(panel.ret[rows], 100.0)})
    noise = ev.build_paths(
        panel,
        config,
        rows,
        {"A": tilt(panel.ret[rows], -100.0)},
    )
    good = ev.h1(config, planted["A"].net, planted["B0"].net, rf, idx)
    bad = ev.h1(config, noise["A"].net, noise["B0"].net, rf, idx)
    assert good["delta_ceq"] > 0 and good["p"] < 0.01
    assert good["ci_low"] > 0 and good["delta_sharpe"] > 0
    assert bad["p"] > 0.99 and bad["delta_ceq"] < 0
    rng = np.random.default_rng(19)
    random_weights = rng.dirichlet(np.ones(N), size=len(rows))
    random_path = ev.build_paths(panel, config, rows, {"A": random_weights})
    random_result = ev.h1(config, random_path["A"].net, random_path["B0"].net, rf, idx)
    assert random_result["delta_ceq"] != 0 and 0 < random_result["p"] < 1
    assert good["p"] == inference.percentile_p_le(
        inference.paired_ceq_delta_draws(
            planted["A"].net, planted["B0"].net, idx, config.loss.lambda_, 52.0
        )
    )


def test_qlike_matches_torch_loss(world) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021]
    rng = np.random.default_rng(2)
    h = panel.rv[rows] * np.exp(rng.normal(0, 0.5, panel.rv[rows].shape))
    active = panel.active[rows]
    floor = config.forecaster.variance_floor
    weekly = ev.weekly_qlike(panel.rv[rows], h, active, floor)
    for i in (0, 7):
        expected = losses.qlike_loss(
            torch.from_numpy(panel.rv[rows][i]), torch.from_numpy(h[i]), floor
        )
        assert weekly[i] == pytest.approx(float(expected), rel=1e-12)


def test_qlike_validates_targets_and_forecast_domain(world) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021]
    rv, active = panel.rv[rows].copy(), panel.active[rows]
    floor = config.forecaster.variance_floor
    h = np.maximum(rv, floor)
    baseline = ev.weekly_qlike(rv, h, active, floor)
    # Inactive cells are never validated.
    h_inactive = h.copy()
    h_inactive[~active] = -1.0
    rv_inactive = rv.copy()
    rv_inactive[~active] = np.nan
    np.testing.assert_array_equal(ev.weekly_qlike(rv_inactive, h_inactive, active, floor), baseline)
    # Zero forecasts and zero realizations are floored, not rejected.
    zero_h = h.copy()
    zero_h[active] = 0.0
    assert np.isfinite(ev.weekly_qlike(rv, zero_h, active, floor)).all()
    cell = tuple(np.argwhere(active)[0])
    for bad_rv in (np.nan, np.inf, -1e-4):
        bad = rv.copy()
        bad[cell] = bad_rv
        with pytest.raises(ValueError, match="realized variance"):
            ev.weekly_qlike(bad, h, active, floor)
    negative = h.copy()
    negative[cell] = -1e-4
    with pytest.raises(ValueError, match="negative variance forecast"):
        ev.weekly_qlike(rv, negative, active, floor)
    with pytest.raises(ValueError, match="negative variance forecast"):
        ev.weekly_qlike(rv, negative, active, floor, allow_missing=True)
    missing = h.copy()
    missing[cell] = np.nan
    with pytest.raises(ValueError, match="non-finite forecast"):
        ev.weekly_qlike(rv, missing, active, floor)
    assert np.isfinite(ev.weekly_qlike(rv, missing, active, floor, allow_missing=True)).any()
    with pytest.raises(ValueError, match="same shape"):
        ev.weekly_qlike(rv, h[:, :-1], active, floor)


def test_h2_sign_of_better_and_worse_forecaster(world) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    idx = ev.bootstrap_for(config, len(rows))
    rv = panel.rv[rows]
    har_h = np.full(rv.shape, panel.rv.mean())
    better = ev.h2(panel, config, rows, har_h, np.sqrt(har_h * rv), idx)
    worse = ev.h2(panel, config, rows, har_h, har_h * np.sqrt(har_h / rv), idx)
    same = ev.h2(panel, config, rows, har_h, har_h.copy(), idx)
    assert better["p"] < 0.01 and better["dm_t"] > 0 and better["r2_oos_log_variance"] > 0
    assert better["r2_ci_low"] <= better["r2_oos_log_variance"] <= better["r2_ci_high"]
    assert better["qlike_f1"] < better["qlike_har"]
    assert worse["p"] > 0.99 and worse["r2_oos_log_variance"] < 0
    assert same["p"] == config.inference.untestable_p
    assert math.isfinite(better["qlike_ewma"])


def test_h3_and_h4_slope_signs_and_p_values(world) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    year_ids = panel.year[rows].astype(np.int64)
    base = ev.build_paths(panel, config, rows, {})["B0"].net
    years = np.tile([1.0, 2.0, 4.0], (len(TEST_YEARS), 1))
    shifts = 0.001 * np.log2(years[0])  # larger training size, higher return
    helped = np.stack([base + s for s in shifts])
    r = ev.h3(config, year_ids, helped, base, years)
    assert r["statistic"] < 0 and not r["positive"] and r["p"] == pytest.approx(1 / 401)
    hurt = ev.h3(config, year_ids, np.stack([base - s for s in shifts]), base, years)
    assert hurt["statistic"] > 0 and hurt["positive"] and hurt["p"] == 1.0
    assert set(r["yearly_slopes"]) == set(TEST_YEARS)
    # exact slope: CEQ shift of 52 * 0.001 * log2(years)
    assert r["statistic"] == pytest.approx(-52 * 0.001, rel=1e-9)

    dq_good = np.stack([-0.1 * np.log2(years[0])[j] * np.ones(len(rows)) for j in range(3)])
    dq_good += np.random.default_rng(0).normal(0, 0.01, len(rows))
    q = ev.h4(config, year_ids, dq_good, years)
    assert q["statistic"] < 0 and q["p"] < 0.01
    q2 = ev.h4(config, year_ids, -dq_good, years)
    assert q2["statistic"] > 0 and q2["p"] > 0.99


def test_training_years_counts(world) -> None:
    config, panel = world
    years = ev.training_years(panel, config, TEST_YEARS)
    assert years.shape == (2, 3)
    np.testing.assert_allclose(years[:, 0], 1.0)
    np.testing.assert_allclose(years[:, 1], 2.0)
    fold = make_folds(panel, config, "test")[0]
    assert years[0, 2] == pytest.approx(len(fold.train_rows) / 20)
    assert years[1, 2] > years[0, 2] > 2.0


# ---------------------------------------------------------------------------------------------
# family M, Holm, hard stops


def test_family_m_uses_h1_indices_and_excluded_stay_in_holm(world, monkeypatch) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    base = ev.build_paths(panel, config, rows, {"A1": tilt(panel.ret[rows], 5.0)})
    a1 = base["A1"]
    paths = {"B0": base["B0"], "A1": a1}
    for name in ev.FAMILY_M:
        net = a1.net + (0.002 if name == "M1" else 0.0)
        paths[name] = ev.PathArrays(net, net, a1.turnover, a1.costs)
    calls = []
    real = inference.bootstrap_indices

    def spy(periods, draws, mean_block, seed):
        calls.append((periods, draws, mean_block, seed))
        return real(periods, draws, mean_block, seed)

    monkeypatch.setattr(inference, "bootstrap_indices", spy)
    rf = panel.rf[rows]
    idx = ev.bootstrap_for(config, len(rows))
    ev.h1(config, a1.net, base["B0"].net, rf, idx)
    out = ev.family_m(panel, config, rows, paths, {}, excluded={"M2"})
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0] == (len(rows), 400, 4.0, 12345)
    tests = {t["variant"]: t for t in out["tests"]}
    expected = inference.percentile_p_le(
        inference.paired_ceq_delta_draws(paths["M1"].net, a1.net, idx, 0.5, 52.0)
    )
    assert tests["M1"]["p"] == expected == pytest.approx(1 / 401)
    assert tests["M2"]["p"] == 1.0 and tests["M2"]["excluded"] and not out["holm"]["M2"]["testable"]
    # Holm keeps all six members: the smallest p is multiplied by 6, not 5
    assert out["holm"]["M1"]["p_holm"] == pytest.approx(6 / 401)
    assert out["holm"]["M1"]["reject"] and not out["holm"]["M3"]["reject"]
    assert tests["M3"]["p"] == 1.0 and tests["M3"]["p_worse"] == 1.0
    assert tests["M1"]["delta_ceq_vs_a1"] > 0
    states = [r["state"] for r in out["m3_regimes"]]
    assert states == [0, 1, 2, 3] and sum(r["weeks"] for r in out["m3_regimes"]) == len(rows)
    assert "omitted" in out["m4"]
    gone = ev.family_m(panel, config, rows, {"B0": paths["B0"]}, {}, excluded={"A1", *ev.FAMILY_M})
    assert all(t["p"] == 1.0 for t in gone["tests"])
    assert all(not h["reject"] and not h["testable"] for h in gone["holm"].values())


def test_primary_holm_excluded_models(world) -> None:
    config, _ = world
    ok = ev.primary_holm(config, 0.01, 0.02, 0.03, excluded=())
    assert ok["H1"]["p_holm"] == pytest.approx(0.03) and ok["H1"]["reject"]
    assert ok["H3"]["p_holm"] == pytest.approx(0.04) and ok["H3"]["reject"]
    no_a1 = ev.primary_holm(config, 0.001, 0.02, 0.001, excluded={"A1"})
    assert not no_a1["H1"]["testable"] and not no_a1["H3"]["testable"]
    assert no_a1["H1"]["p"] == 1.0 and not no_a1["H1"]["reject"]
    assert no_a1["H2"]["p_holm"] == pytest.approx(0.06) and not no_a1["H2"]["reject"]
    no_f1 = ev.primary_holm(config, 0.001, 0.001, 0.001, excluded={"F1"})
    assert not no_f1["H2"]["testable"] and no_f1["H1"]["reject"]


def test_too_good_and_active_counts(world) -> None:
    config, panel = world
    flagged = ev.too_good(config, {"A1": 0.4, "M1": 0.51, "M2": float("nan")}, 0.25)
    assert not flagged["ok"] and flagged["violations"] == ["F1", "M1", "M2"]
    assert ev.too_good(config, {"A1": 0.5}, 0.2)["ok"]
    assert ev.too_good(config, {"A1": 0.1}, None)["ok"]

    report = ev.active_counts_by_year(panel, config)
    assert report["ok"] and [r["year"] for r in report["table"]] == [2021, 2022]
    assert all(r["min_active"] == N == r["max_active"] for r in report["table"])
    row = int(np.flatnonzero(panel.year == 2022)[3])
    active = panel.active.copy()
    active[row, 0] = False
    short = ev.active_counts_by_year(replace(panel, active=active), config)
    assert not short["ok"] and short["table"][1]["bad_weeks"] == 1
    missing = panel.missing_count.copy()
    missing[row, 1] = 1
    gap = ev.active_counts_by_year(replace(panel, missing_count=missing), config)
    assert not gap["ok"] and gap["table"][1]["missing_holding_returns"] == 1
    outside = panel.missing_count.copy()
    outside[int(np.flatnonzero(panel.year == 2019)[0]), 1] = 1
    assert ev.active_counts_by_year(replace(panel, missing_count=outside), config)["ok"]


def test_regime_states_use_training_medians(world) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    states = ev.regime_states(panel, config, rows)
    assert set(np.unique(states)) <= {0, 1, 2, 3} and len(np.unique(states)) == 4
    fold = make_folds(panel, config, "test")[0]
    stats = fit_stats(panel, fold.train_rows)
    macro = panel.x_macro_raw[fold.eval_rows]
    expected = 2 * (macro[:, 1] > stats.median_dfy) + (macro[:, 0] > stats.median_tms)
    np.testing.assert_array_equal(states[: len(fold.eval_rows)], expected)


def test_direction_metrics(world) -> None:
    config, panel = world
    rows = eval_rows(panel, config)[2021]
    from aatc.study5.folds import direction_labels

    labels = direction_labels(panel, rows).numpy()
    perfect = ev.direction_metrics(panel, rows, np.where(labels > 0, 0.9, 0.1), config)
    assert perfect["auc"] == 1.0 and perfect["accuracy"] == 1.0 and perfect["brier"] < 0.02
    flat = ev.direction_metrics(panel, rows, np.full(labels.shape, 0.5), config)
    assert flat["auc"] == pytest.approx(0.5) and flat["brier"] == pytest.approx(0.25, abs=0.01)
    assert flat["brier"] >= flat["brier_prevalence"] - 1e-12


@pytest.mark.parametrize("token, expected", [("0p003", 0.003), ("0.003", 0.003), ("1e-05", 1e-5)])
def test_tuning_gap_size_tokens(token, expected) -> None:
    assert ev._parse_token(token) == expected
    match = ev.re.fullmatch(r"lr(.+)_wd(.+)", "lr0.003_wd1e-05")
    assert match is not None
    assert tuple(ev._parse_token(part) for part in match.groups()) == (0.003, 1e-5)


def test_tuning_gap_reads_frozen_recipe_units(world, tmp_path) -> None:
    config, _ = world
    epochs = np.array([50, 100, 200], dtype=np.int64)
    for seed, base in ((0, 1.0), (1, 2.0)):
        put(
            tmp_path,
            "tuning",
            "M5a",
            2018,
            "lr0p003_wd0p0001",
            seed,
            np.zeros(1, dtype=np.int64),
            epochs=epochs,
            validation=base + np.array([0.0, 0.5, 1.0]),
            train_value=np.array([0.0, 0.1, 0.2]) + base * 0.1,
        )
    put(
        tmp_path,
        "tuning",
        "M5a",
        2018,
        "lr0p01_wd0p0001",
        0,
        np.zeros(1, dtype=np.int64),
        epochs=epochs,
        validation=np.zeros(3),
        train_value=np.zeros(3),
    )
    gap = ev.tuning_gap(config, tmp_path / "tuning", "M5a")
    assert gap is not None
    assert gap["epochs"] == 100.0
    assert gap["validation"] == pytest.approx(2.0) and gap["train"] == pytest.approx(0.25)
    assert gap["gap"] == pytest.approx(gap["validation"] - gap["train"])
    assert ev.tuning_gap(config, tmp_path / "tuning", "M5b") is None  # recipe not frozen


# ---------------------------------------------------------------------------------------------
# secondary tables and costs


def test_cost_sensitivity_changes_only_costs(world) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    w = {"A1": tilt(panel.ret[rows], 30.0)}
    low = ev.build_paths(panel, config, rows, w, ev.kappa_of(config, 5))["A1"]
    high = ev.build_paths(panel, config, rows, w, ev.kappa_of(config, 25))["A1"]
    np.testing.assert_array_equal(low.gross, high.gross)
    np.testing.assert_array_equal(low.turnover, high.turnover)
    np.testing.assert_allclose(high.costs, low.costs * 5, rtol=1e-12)
    sec = ev.secondary(panel, config, rows, w)
    table = pd.DataFrame(sec["cost_sensitivity"])
    a1 = table[table.path == "A1"].set_index("kappa_bps")
    assert list(a1.index) == [0.0, 5.0, 10.0]
    assert a1.loc[0.0, "total_costs"] == 0.0
    assert a1.loc[10.0, "total_costs"] == pytest.approx(2 * a1.loc[5.0, "total_costs"])
    assert a1.mean_turnover.nunique() == 1
    assert a1.ceq.is_monotonic_decreasing
    b1 = table[table.path == "B1"]
    assert b1.ceq.nunique() == 1 and (b1.total_costs == 0).all()


def test_secondary_tables_and_metrics_match_reference(world) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    w = {"A1": tilt(panel.ret[rows], 30.0)}
    sec = ev.secondary(panel, config, rows, w)
    names = {r["path"] for r in sec["summary"]}
    assert names == {"B0", "B1", "A1"}
    assert {r["period"] for r in sec["subperiods"]} == {"2021-2021", "2022-2022"}
    assert {r["year"] for r in sec["by_year"]} == set(TEST_YEARS)
    paths = ev.build_paths(panel, config, rows, w)
    rf = panel.rf[rows]
    ref = path_metrics(
        paths["A1"].net,
        rf,
        paths["A1"].turnover,
        paths["A1"].costs,
        annualization=52,
        lambda_=0.5,
        calendar_days=500.0,
    )
    got = {r["path"]: r for r in sec["summary"]}["A1"]
    for key, ref_key in (
        ("sharpe", "sharpe"),
        ("ceq", "ceq"),
        ("max_drawdown", "max_drawdown"),
        ("mean_turnover", "mean_turnover"),
        ("total_costs", "total_costs"),
    ):
        assert got[key] == pytest.approx(ref[ref_key], abs=1e-12)
    # subperiods slice the one continuous path
    sub = {(r["path"], r["period"]): r for r in sec["subperiods"]}
    year = panel.year[rows]
    assert sub[("A1", "2022-2022")]["total_costs"] == pytest.approx(
        paths["A1"].costs[year == 2022].sum()
    )


# ---------------------------------------------------------------------------------------------
# end to end, determinism, tables


def test_evaluate_all_end_to_end(world, tmp_path) -> None:
    config, panel = world
    build_runs(tmp_path, config, panel)
    res = ev.evaluate_all(config, panel, tmp_path, excluded={"M2"})
    assert res["h1"]["p"] < 0.05 and res["h1"]["delta_ceq"] > 0
    assert res["h2"]["p"] < 0.05 and res["h2"]["r2_oos_log_variance"] > 0
    assert res["h3"]["statistic"] < 0 and not res["h3"]["positive"]
    assert res["h4"]["statistic"] < 0
    assert {r["size"] for r in res["h3"]["table"]} == {"1", "2", "all"}
    assert set(res["primary_holm"]) == {"H1", "H2", "H3"}
    tests = {t["variant"]: t for t in res["family_m"]["tests"]}
    assert tests["M2"]["excluded"] and tests["M2"]["p"] == 1.0
    assert set(tests) == set(ev.FAMILY_M)
    assert res["hard_stops"]["s5_4"]["ok"]
    assert {r["path"] for r in res["secondary"]["summary"]} == {
        "B0",
        "B1",
        "B2",
        "A1",
        "A1S",
        *{v for v in ev.FAMILY_M if v != "M2"},
    }
    assert not res["hard_stops"]["s5_2"]["ok"]  # the planted look-ahead signal is too good


def test_evaluate_all_a1_excluded_makes_h1_h3_and_family_untestable(world, tmp_path) -> None:
    config, panel = world
    build_runs(tmp_path, config, panel, skip=("A1",))
    res = ev.evaluate_all(config, panel, tmp_path, excluded={"A1"})
    assert res["h1"]["p"] == 1.0 and res["h3"]["p"] == 1.0
    assert not res["primary_holm"]["H1"]["testable"] and res["primary_holm"]["H2"]["testable"]
    assert all(t["p"] == 1.0 for t in res["family_m"]["tests"])
    assert all(not h["reject"] for h in res["family_m"]["holm"].values())
    assert "B2" in {r["path"] for r in res["secondary"]["summary"]}


def test_outputs_deterministic_and_independent_of_unit_order(world, tmp_path) -> None:
    config, panel = world
    build_runs(tmp_path / "a", config, panel)
    build_runs(tmp_path / "b", config, panel, reverse=True)
    first = ev.evaluate_all(config, panel, tmp_path / "a")
    again = ev.evaluate_all(config, panel, tmp_path / "a")
    reordered = ev.evaluate_all(config, panel, tmp_path / "b")
    dump = lambda r: json.dumps(_plain(r), sort_keys=True)  # noqa: E731
    assert dump(first) == dump(again) == dump(reordered)
    a = ev.load_task(tmp_path / "a" / "walkforward", "A1", [2022, 2021], [1, 0])
    b = ev.load_task(tmp_path / "b" / "walkforward", "A1", [2021, 2022], [0, 1])
    np.testing.assert_array_equal(a.weights, b.weights)


def test_write_tables_utf8_lf_and_summary(world, tmp_path) -> None:
    config, panel = world
    build_runs(tmp_path / "runs", config, panel)
    res = ev.evaluate_all(config, panel, tmp_path / "runs", excluded={"M5b"})
    res["hard_stops"]["s5_2"]["ok"] = True
    out = tmp_path / "final"
    names = write_tables(res, out)
    assert "summary.json" in names and "h1.json" in names and "secondary_summary.csv" in names
    assert "family_m_tests.csv" in names and "h3_table.csv" in names
    assert sorted(p.name for p in out.iterdir()) == sorted([*names, "tables_manifest.json"])
    manifest = json.loads((out / "tables_manifest.json").read_bytes())
    assert sorted(manifest["files"]) == names
    for path in out.iterdir():
        raw = path.read_bytes()
        assert b"\r" not in raw and raw.endswith(b"\n")
        raw.decode("utf-8")
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary == json.loads(json.dumps(_plain(summary_of(res))))
    assert set(summary["primary"]) == {"H1", "H2", "H3"} and set(summary["family_m"]) == set(
        ev.FAMILY_M
    )
    assert summary["excluded"] == ["M5b"] and summary["family_m"]["M5b"]["p"] == 1.0
    assert summary["years"] == list(TEST_YEARS)
    frame = pd.read_csv(out / "family_m_tests.csv")
    assert list(frame.variant) == list(ev.FAMILY_M)
    assert not (tmp_path / "runs" / "final").exists()


@pytest.mark.parametrize("which", ["har", "net"])
def test_h2_rejects_nonfinite_active_forecast(world, which) -> None:
    config, panel = world
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    har = panel.rv[rows].copy()
    net = har.copy()
    (har if which == "har" else net)[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite forecast"):
        ev.h2(panel, config, rows, har, net, ev.bootstrap_for(config, len(rows)))


def test_load_excluded_flat_verdict(tmp_path) -> None:
    path = tmp_path / "controls" / "verdict.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"A1": {"passed": True}, "M1": {"passed": False}}), encoding="utf-8")
    lock = {"config_sha256": "c", "protocol_sha256": "p"}
    with pytest.raises(ValueError, match="metadata"):
        tables.load_excluded(tmp_path, lock)
    meta = path.with_name("verdict_meta.json")
    meta.write_text(json.dumps({"config_hash": "wrong", "protocol_hash": "p"}), encoding="utf-8")
    with pytest.raises(ValueError, match="hashes"):
        tables.load_excluded(tmp_path, lock)
    meta.write_text(json.dumps({"config_hash": "c", "protocol_hash": "p"}), encoding="utf-8")
    assert tables.load_excluded(tmp_path, lock) == frozenset({*ev.FAMILY_M, "F1", "A1S"})


def test_evaluate_all_shares_bootstrap_indices(world, tmp_path, monkeypatch) -> None:
    config, panel = world
    build_runs(tmp_path, config, panel)
    seen = []
    original_h1, original_family = ev.h1, ev.family_m

    def h1_spy(config, net_a, net_b, rf, indices, **kwargs):
        seen.append(indices)
        return original_h1(config, net_a, net_b, rf, indices, **kwargs)

    def family_spy(panel, config, rows, paths, outputs, excluded, indices, **kwargs):
        seen.append(indices)
        return original_family(panel, config, rows, paths, outputs, excluded, indices, **kwargs)

    monkeypatch.setattr(ev, "h1", h1_spy)
    monkeypatch.setattr(ev, "family_m", family_spy)
    ev.evaluate_all(config, panel, tmp_path)
    assert len(seen) == 4 and all(idx is seen[0] for idx in seen)


@pytest.mark.parametrize("stop", ["s5_2", "s5_4"])
def test_hard_stop_removes_owned_tables(world, tmp_path, stop) -> None:
    config, panel = world
    build_runs(tmp_path / "runs", config, panel)
    result = ev.evaluate_all(config, panel, tmp_path / "runs")
    result["hard_stops"]["s5_2"]["ok"] = True
    out = tmp_path / "out"
    write_tables(result, out)
    assert (out / "summary.json").exists()
    result["hard_stops"][stop]["ok"] = False
    with pytest.raises(RuntimeError, match="blocked"):
        write_tables(result, out)
    assert [p.name for p in out.iterdir()] == ["hard_stop.json"]
    assert json.loads((out / "hard_stop.json").read_text(encoding="utf-8"))["blocked"]


def test_run_evaluation_synthetic(world, tmp_path, monkeypatch) -> None:
    config, panel = world
    runs = tmp_path / tables.RUN_ROOT
    build_runs(runs, config, panel)
    write_evaluation_provenance(tmp_path, config, {"A1S"})
    verdict = runs / "controls" / "verdict.json"
    verdict.parent.mkdir(parents=True)
    verdict.write_text(
        json.dumps({name: {"passed": True} for name in ("A1", *ev.FAMILY_M, "F1")}),
        encoding="utf-8",
    )
    verdict.with_name("verdict_meta.json").write_text(
        json.dumps({"config_hash": "c", "protocol_hash": "p"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        tables, "verify_freeze", lambda *args: {"config_sha256": "c", "protocol_sha256": "p"}
    )
    monkeypatch.setattr(tables, "load_config", lambda path: config)
    monkeypatch.setattr(tables, "build_panel", lambda config, root, phase: panel)
    out = tmp_path / "output"
    with pytest.raises(RuntimeError, match="blocked"):
        tables.run_evaluation(tmp_path, out)
    assert [p.name for p in out.iterdir()] == ["hard_stop.json"]


def test_run_evaluation_success_and_stale_cleanup(world, tmp_path, monkeypatch) -> None:
    config, panel = world
    data = config.model_dump()
    data["too_good"]["delta_sharpe_vs_equal_weight"] = 1e9
    data["too_good"]["r2_oos_log_variance_vs_har"] = 1e9
    config = StudyConfig.model_validate(data)
    runs = tmp_path / tables.RUN_ROOT
    build_runs(runs, config, panel)
    write_evaluation_provenance(tmp_path, config, {"A1S"})
    verdict = runs / "controls" / "verdict.json"
    verdict.parent.mkdir(parents=True)
    verdict.write_text(
        json.dumps({name: {"passed": True} for name in ("A1", *ev.FAMILY_M, "F1")}),
        encoding="utf-8",
    )
    verdict.with_name("verdict_meta.json").write_text(
        json.dumps({"config_hash": "c", "protocol_hash": "p"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        tables, "verify_freeze", lambda *args: {"config_sha256": "c", "protocol_sha256": "p"}
    )
    monkeypatch.setattr(tables, "run_etf_continuity", lambda *args, **kwargs: [{"model": "A1"}])
    monkeypatch.setattr(tables, "load_config", lambda path: config)
    monkeypatch.setattr(tables, "build_panel", lambda config, root, phase: panel)
    out = tmp_path / "output"
    result = tables.run_evaluation(tmp_path, out)
    assert result["years"] == list(TEST_YEARS)
    assert (out / "h1.json").exists()
    result.pop("h1")
    write_tables(result, out)
    assert not (out / "h1.json").exists()
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["years"] == list(
        TEST_YEARS
    )


def test_subperiod_does_not_use_etf_year(world) -> None:
    config, panel = world
    data = config.model_dump()
    data["etf_check"]["first_year"] = 2019
    changed = StudyConfig.model_validate(data)
    rows = np.concatenate(list(eval_rows(panel, config).values()))
    periods = ev.secondary(panel, changed, rows, {})["subperiods"]
    assert {row["period"] for row in periods} == {"2021-2021", "2022-2022"}


def test_interval_rejects_all_missing(world) -> None:
    config, _ = world
    with pytest.raises(ValueError, match="no finite"):
        ev._interval(config, np.array([np.nan, np.nan]))
