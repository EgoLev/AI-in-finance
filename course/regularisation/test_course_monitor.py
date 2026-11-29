"""Regression checks for deterministic checkpoint monitoring and weight restoration."""

import pytest
import torch
from course_monitor import fit_monitored, patience_choice

from aatc.config import load_protocol
from aatc.models.residual import feature_dimension
from aatc.training.loss import allocation_loss
from aatc.training.trainer import predict, train_model

pytestmark = pytest.mark.unit


def test_patience_restores_weights_even_when_epoch_zero_is_best():
    config = load_protocol()
    generator = torch.Generator().manual_seed(41)
    x = torch.randn((16, feature_dimension(config)), generator=generator, dtype=torch.float64)
    x[:, 0] = torch.linspace(-1, 1, len(x))
    q = torch.eye(4, dtype=torch.float64)[:3].expand(len(x), -1, -1)
    r = torch.zeros((len(x), 4), dtype=torch.float64)
    r[:, 0], r[:, 1] = x[:, 0] * 0.03, -x[:, 0] * 0.03
    anchor = torch.zeros(3, dtype=torch.float64)
    settings = {"lambda_": 0.5, "epochs": 8, "seed": 0, "lr": 0.01, "weight_decay": 0.01}
    model, monitor = fit_monitored(
        "linear", anchor, (x, q, r), (x, q, -r), config, patience=3, **settings
    )
    best, stopped = patience_choice(monitor.history, 3)
    assert best.epochs == monitor.best_epoch == 0
    assert stopped == 3
    pred = predict(model, x)
    torch.testing.assert_close(pred, anchor.softmax(-1).expand_as(pred), atol=0, rtol=0)
    assert monitor.history[-1].train_loss < best.train_loss
    assert monitor.history[-1].val_loss > best.val_loss


def test_recording_daily_epochs_preserves_the_archived_stochastic_training_path():
    config = load_protocol()
    generator = torch.Generator().manual_seed(2)
    x = torch.randn((10, feature_dimension(config)), generator=generator, dtype=torch.float64)
    q = torch.eye(4, dtype=torch.float64)[:3].expand(len(x), -1, -1)
    r = torch.randn((len(x), 4), generator=generator, dtype=torch.float64) * 0.01
    anchor = torch.zeros(3, dtype=torch.float64)
    settings = {"lambda_": 0.5, "epochs": 5, "seed": 0, "lr": 0.01, "weight_decay": 0.01}
    reference = train_model("mlp", anchor, x, q, r, config, **settings)
    _, monitor = fit_monitored("mlp", anchor, (x, q, r), (x, q, r), config, **settings)
    assert [point.epochs for point in monitor.history] == list(range(6))
    actual = allocation_loss(predict(reference, x), q, r, config, 0.5, training=False)
    assert float(actual) == monitor.history[-1].train_loss


@pytest.mark.parametrize("with_validation", [False, True])
def test_cpu_checkpoint_restores_the_chunked_dropout_trajectory(tmp_path, with_validation):
    from course_monitor import Execution

    config = load_protocol()
    generator = torch.Generator().manual_seed(29)
    x = torch.randn((12, 5, feature_dimension(config)), generator=generator, dtype=torch.float64)
    q = torch.eye(4, dtype=torch.float64)[:3].expand(len(x), -1, -1)
    r = torch.randn((len(x), 4), generator=generator, dtype=torch.float64) * 0.01
    validation = (x, q, r) if with_validation else None
    anchor = torch.zeros(3, dtype=torch.float64)
    params = {
        "lambda_": 0.5,
        "seed": 5,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "execution": Execution(threads=2, chunk_size=4, save_every=1),
    }
    expected, full = fit_monitored(
        "transformer", anchor, (x, q, r), validation, config, epochs=4, **params
    )
    path = tmp_path / "resume.pt"
    fit_monitored(
        "transformer", anchor, (x, q, r), validation, config, epochs=2, resume_path=path, **params
    )
    resumed, partial = fit_monitored(
        "transformer", anchor, (x, q, r), validation, config, epochs=4, resume_path=path, **params
    )
    assert partial == full
    torch.testing.assert_close(predict(resumed, x), predict(expected, x), rtol=0, atol=0)
    assert torch.get_num_threads() == 2


def test_bootstrap_smaller_chunks_keep_the_archived_intervals():
    import numpy as np
    from course_evaluation import bootstrap_scores

    from aatc.config import BOOTSTRAP_CI_QUANTILES
    from aatc.evaluation.inference import bootstrap_pair, stationary_indices

    config = load_protocol()
    settings = config.evaluation.bootstrap
    rng = np.random.default_rng(31)
    model, benchmark, rf = rng.normal(0.001, 0.02, size=(3, 24))
    indices = stationary_indices(24, settings.draws, settings.mean_block, settings.seed)
    delta = bootstrap_scores(model, rf, indices, config) - bootstrap_scores(
        benchmark, rf, indices, config
    )
    expected, raw = bootstrap_pair(model, benchmark, rf, config, settings.mean_block)
    np.testing.assert_array_equal(delta, raw)
    np.testing.assert_array_equal(np.quantile(delta, BOOTSTRAP_CI_QUANTILES, axis=0), expected)


def test_negative_sharpe_uses_net_excess_returns_and_has_finite_gradients():
    from course_candidate_benchmark import objective

    from aatc.portfolio.simulator import combine, simulate

    config = load_protocol()
    alloc = torch.tensor(
        [[0.40, 0.30, 0.30], [0.50, 0.30, 0.20], [0.35, 0.25, 0.40]],
        dtype=torch.float64,
        requires_grad=True,
    )
    q = torch.eye(4, dtype=torch.float64)[:3].expand(3, -1, -1)
    r = torch.tensor(
        [[0.02, 0.03, -0.01, 0.01], [-0.04, 0.0, 0.02, 0.0], [0.03, -0.01, 0.03, 0.0]],
        dtype=torch.float64,
    )
    rf = torch.tensor([0.0002, 0.0007, 0.0003], dtype=torch.float64)
    actual = objective(config, "negative_sharpe", rf)(alloc, q, r)
    simulated = simulate(
        combine(alloc, q),
        r,
        config.costs.kappa_bps_primary / 10000,
        smooth_eps=config.training.smooth_abs_eps,
    )
    excess = simulated.net_returns - rf
    expected = (
        -(config.evaluation.annualization**0.5) * excess.mean() / (excess.var() + 1e-12).sqrt()
    )
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert alloc.grad is not None and torch.isfinite(alloc.grad).all()


def test_ridge_predictions_ignore_validation_outcomes():
    from course_candidate_benchmark import ridge_allocations

    generator = torch.Generator().manual_seed(4)
    x = torch.randn(12, 4, 3, generator=generator, dtype=torch.float64)
    q = torch.eye(4, dtype=torch.float64)[:3].expand(12, -1, -1)
    r = torch.randn(12, 4, generator=generator, dtype=torch.float64) * 0.01
    anchor = torch.zeros(3, dtype=torch.float64)
    train = (x[:8], q[:8], r[:8])
    validation = (x[8:], q[8:], r[8:])
    poisoned = (x[8:], 2 * q[8:], 100 * r[8:])
    expected = ridge_allocations(train, validation, anchor, [0, 1, 2])
    actual = ridge_allocations(train, poisoned, anchor, [0, 1, 2])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.sum(-1), torch.ones(4, dtype=torch.float64))
    assert (actual >= 0).all()


def test_expanded_sharpe_route_allows_a_bounded_mean_variance_tradeoff():
    from course_expanded import compare

    baseline = {"net_sharpe": 1.0, "weekly_mv": 0.002, "turnover": 0.10, "instability": 0.12}
    challenger = {**baseline, "net_sharpe": 1.15, "weekly_mv": 0.0019}
    rows = {
        str(year): {"reference": {"0": baseline}, "candidate": {"0": challenger}}
        for year in (2010, 2011, 2012)
    }
    result = compare(rows, "candidate")
    assert set(result["qualifying_routes"]) == {"sharpe"}


def test_expanded_turnover_route_requires_stable_sleeve_weights():
    from course_expanded import compare

    baseline = {"net_sharpe": 1.0, "weekly_mv": 0.002, "turnover": 0.10, "instability": 0.12}
    challenger = {**baseline, "turnover": 0.07}
    rows = {
        str(year): {"reference": {"0": baseline}, "candidate": {"0": challenger}}
        for year in (2010, 2011, 2012)
    }
    assert set(compare(rows, "candidate")["qualifying_routes"]) == {"turnover"}
    challenger["instability"] = 0.13
    assert not compare(rows, "candidate")["qualifying_routes"]
