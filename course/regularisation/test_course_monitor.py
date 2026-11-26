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
