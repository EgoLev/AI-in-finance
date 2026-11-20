"""Pre-fixed synthetic controls: no architecture, optimizer or generator tuning after results."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from joblib import Parallel, delayed, parallel_config

from aatc.config import CPU_THREADS, load_protocol
from aatc.models.allocation import project_simplex, simplex_vertex_mask
from aatc.models.eligibility import assess_controls
from aatc.models.residual import MODEL_NAMES
from aatc.models.static import fit_static
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import allocation_loss
from aatc.training.trainer import predict, train_model

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(scope="module")
def control_context(pytestconfig):
    path = pytestconfig.getoption("--control-calibration")
    calibration = json.loads(Path(path).read_text(encoding="utf-8")) if path else None
    return {
        "outcomes": {name: {} for name in MODEL_NAMES},
        "metrics": {},
        "selected": calibration["selected"] if calibration else {},
        "calibration": path,
        "execution": {
            "workers": load_protocol().calibration.n_jobs,
            "torch_threads_per_worker": CPU_THREADS,
            "device": "cpu",
            "dtype": "float64",
        },
    }


def settings(name, selected):
    config = load_protocol()
    item = selected.get(name, {})
    return {
        "epochs": item.get("epochs", getattr(config.training.epochs, name))
        or max(config.training.epoch_grid),
        "lr": item.get("lr"),
        "weight_decay": item.get("weight_decay"),
    }


def record(context, name, check, passed, metrics):
    context["outcomes"][name][check] = bool(passed)
    context["metrics"].setdefault(name, {})[check] = {"passed": bool(passed), **metrics}
    # Optional-model failure is an exclusion, never a skipped or retried experiment.
    assert passed or name not in ("linear", "mlp"), f"required {name} failed {check}"


def control_data(seed, *, signal="last", periods=256):
    """Feature observed today plants next-week alpha; noise outcomes are generated independently."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.1, (periods, 60, 35))
    observable = rng.choice([-1.0, 1.0], periods)
    if signal == "sequence":
        x[:, -1] = 0.0
        x[:, -11, 0] = observable
    else:
        x[:, -1, 0] = observable
    returns = rng.normal(0.0, 0.01, (periods, 4))
    if signal != "noise":
        returns[:, 0] += 0.025 * observable
        returns[:, 1] -= 0.025 * observable
    returns += 0.001
    Q = np.broadcast_to(np.eye(4)[:3], (periods, 3, 4)).copy()
    return torch.tensor(x), torch.tensor(Q), torch.tensor(returns)


def sharpe(returns):
    return float(returns.mean() / returns.std(correction=1)) * math.sqrt(
        load_protocol().evaluation.annualization
    )


def control_fit(name, signal, seed=19, selected=None):
    config = load_protocol()
    x, Q, R = control_data(seed, signal=signal)
    split = 160
    b = fit_static(Q[:split], R[:split], config, 0.5)
    model = train_model(
        name,
        b,
        x[:split],
        Q[:split],
        R[:split],
        config,
        lambda_=0.5,
        seed=0,
        **settings(name, selected or {}),
    )
    alloc = predict(model, x[split:])
    kappa = config.costs.kappa_bps_primary / 10000
    learned = simulate(combine(alloc, Q[split:]), R[split:], kappa)
    static = simulate(combine(b.softmax(-1).expand(len(alloc), -1), Q[split:]), R[split:], kappa)
    return sharpe(learned.net_returns) - sharpe(static.net_returns)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_overfit_check(name, tmp_path, control_context):
    config = load_protocol()
    x, Q, R = control_data(7, periods=30)
    b = fit_static(Q, R, config, 0.5)
    before = float(allocation_loss(b.softmax(-1).expand(30, -1), Q, R, config, 0.5))
    model = train_model(
        name,
        b,
        x,
        Q,
        R,
        config,
        lambda_=0.5,
        seed=0,
        **settings(name, control_context["selected"]),
    )
    after = float(allocation_loss(predict(model, x), Q, R, config, 0.5))
    metrics = {"name": name, "static_loss": before, "learned_loss": after}
    if name == "mlp_flat":
        alloc = predict(model, x)
        with torch.no_grad():
            raw = model.a_star + model.epsilon * (model.g(x.flatten(1)).softmax(-1) - 1 / 3)
        ranks = [
            int(torch.linalg.matrix_rank(torch.autograd.functional.jacobian(project_simplex, row)))
            for row in raw
        ]
        metrics["exact_vertex_share"] = float(simplex_vertex_mask(alloc).double().mean())
        metrics["projection_jacobian_ranks"] = ranks
    (tmp_path / "control.json").write_text(json.dumps(metrics), encoding="utf-8")
    record(control_context, name, "overfit", after < before - 0.001, metrics)


@pytest.mark.parametrize("name", ["linear", "mlp"])
def test_positive_last_day(name, tmp_path, control_context):
    delta = control_fit(name, "last", selected=control_context["selected"])
    (tmp_path / "control.json").write_text(
        json.dumps({"model": name, "delta_sharpe": delta}), encoding="utf-8"
    )
    record(control_context, name, "last_day", delta > 0.5, {"delta_sharpe": delta})


def test_positive_sequence(tmp_path, control_context):
    config = load_protocol()
    names = ("transformer", "lstm")
    with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
        values = Parallel(n_jobs=config.calibration.n_jobs)(
            delayed(control_fit)(name, "sequence", selected=control_context["selected"])
            for name in names
        )
    mlp = control_fit("mlp", "sequence", selected=control_context["selected"])
    results = dict(zip(names, values, strict=True))
    (tmp_path / "control.json").write_text(
        json.dumps({**results, "mlp_delta_sharpe": mlp}),
        encoding="utf-8",
    )
    for name, value in results.items():
        record(
            control_context,
            name,
            "sequence",
            value > mlp,
            {"delta_sharpe": value, "mlp_delta_sharpe": mlp},
        )


@pytest.mark.parametrize("name", ["linear", "lstm"])
def test_negative_noise(name, tmp_path, control_context):
    config = load_protocol()
    with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
        deltas = Parallel(n_jobs=config.calibration.n_jobs)(
            delayed(control_fit)(name, "noise", seed=seed, selected=control_context["selected"])
            for seed in range(20)
        )
    mean = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / math.sqrt(len(deltas)))
    (tmp_path / "control.json").write_text(
        json.dumps({"deltas": deltas, "mean": mean, "se": se}), encoding="utf-8"
    )
    record(
        control_context,
        name,
        "noise",
        np.isfinite(deltas).all() and mean <= 2 * se,
        {"deltas": deltas, "mean": mean, "se": se},
    )


def test_control_eligibility(tmp_path, control_context):
    config = load_protocol()
    for name in MODEL_NAMES:
        assert "overfit" in control_context["outcomes"][name]
    for name in ("linear", "mlp"):
        assert "last_day" in control_context["outcomes"][name]
    for name in ("transformer", "lstm"):
        assert "sequence" in control_context["outcomes"][name]
    for name in ("linear", "lstm"):
        assert "noise" in control_context["outcomes"][name]
    result = assess_controls(control_context["outcomes"], config)
    report = {
        **control_context,
        "included": result.included,
        "excluded": result.excluded,
        "hard_stops": result.hard_stops,
    }
    (tmp_path / "control.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    assert not result.hard_stops, result.hard_stops
