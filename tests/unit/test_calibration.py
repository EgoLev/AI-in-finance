"""Checkpoint/RNG equivalence, complete seed means, ties and immutable resume."""

import itertools

import pytest
import torch

from aatc.config import load_protocol
from aatc.evaluation import calibration
from aatc.models.residual import MODEL_NAMES, study_models
from aatc.training.loss import allocation_loss
from aatc.training.trainer import predict, train_checkpoints, train_model

pytestmark = pytest.mark.unit


def tiny():
    config = load_protocol()
    config = config.model_copy(
        update={
            "frozen": False,
            "training": config.training.model_copy(update={"epoch_grid": (1, 2, 3)}),
        }
    )
    rng = torch.Generator().manual_seed(29)
    x = torch.randn((6, 60, 35), generator=rng, dtype=torch.float64)
    Q = torch.eye(4, dtype=torch.float64)[:3].expand(6, -1, -1).clone()
    R = torch.randn((6, 4), generator=rng, dtype=torch.float64) * 0.02
    return config, (x, Q, R), torch.zeros(3, dtype=torch.float64)


@pytest.mark.parametrize("name", ["mlp", "transformer"])
def test_checkpoints_equal_independently_trained_prefixes_and_preserve_rng(name):
    config, batch, b = tiny()
    model, points = train_checkpoints(
        name, b, batch, batch, config, lambda_=0.5, seed=8, lr=1e-3, weight_decay=1e-4
    )
    checkpoint_rng = torch.get_rng_state().clone()
    for point in points:
        prefix = train_model(
            name,
            b,
            *batch,
            config,
            lambda_=0.5,
            seed=8,
            epochs=point.epochs,
            lr=1e-3,
            weight_decay=1e-4,
        )
        expected = float(
            allocation_loss(predict(prefix, batch[0]), *batch[1:], config, 0.5, training=False)
        )
        assert point.val_loss == expected and point.train_loss == expected
    assert torch.equal(torch.get_rng_state(), checkpoint_rng)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, prefix.state_dict()[key], atol=0, rtol=0)


def records(config):
    return [
        {
            "model": name,
            "lr": lr,
            "weight_decay": wd,
            "seed": seed,
            "checkpoints": [
                {"epochs": e, "train_loss": 0.1, "val_loss": 0.2}
                for e in config.training.epoch_grid
            ],
        }
        for name, lr, wd, seed in itertools.product(
            study_models(config),
            config.training.lr_grid,
            config.training.weight_decay_grid,
            config.calibration.calib_seeds,
        )
    ]


def test_exhaustive_grid_seed_means_ties_and_excluded_model_omission():
    config = load_protocol()
    rows, chosen = calibration.aggregate_grid(records(config), config)
    assert set(chosen) == {"linear", "mlp", "transformer", "linear_flat"}
    assert len(rows) == 4 * 3 * 2 * 3
    assert all(len(row["seed_val_losses"]) == 3 for row in rows)
    for choice in chosen.values():
        assert (choice["epochs"], choice["weight_decay"], choice["lr"]) == (100, 1e-2, 1e-4)
    values = records(config)
    for item in values:
        if item["model"] == "linear" and item["lr"] == 1e-2 and item["weight_decay"] == 1e-4:
            for point in item["checkpoints"]:
                point["val_loss"] = -10 if item["seed"] == 0 else 10
        if item["model"] == "linear" and item["lr"] == 1e-3 and item["weight_decay"] == 1e-4:
            item["checkpoints"][1]["val_loss"] = -0.2
    _, chosen = calibration.aggregate_grid(values, config)
    assert (chosen["linear"]["epochs"], chosen["linear"]["lr"]) == (300, 1e-3)
    with pytest.raises(ValueError, match="every registered seed"):
        calibration.aggregate_grid(values[:-1], config)


def test_completed_trajectory_reuse_refuses_changed_provenance(tmp_path, monkeypatch):
    config, batch, b = tiny()
    data = calibration.CalibrationInputs(batch, batch, b, {})
    args = ("linear", 1e-3, 1e-4, 0, data, config, 0.5)
    first = calibration._trajectory(*args, "signature", tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("a completed trajectory must not be trained again")

    monkeypatch.setattr(calibration, "train_checkpoints", forbidden)
    assert calibration._trajectory(*args, "signature", tmp_path) == first
    with pytest.raises(ValueError, match="provenance differs"):
        calibration._trajectory(*args, "changed", tmp_path)


def test_grid_writer_completes_once_and_refuses_output_overwrite(tmp_path, monkeypatch):
    # Synthetic unit test: desktop RAM pressure must not determine fixture eligibility.
    from aatc.execution import choose_workers

    monkeypatch.setattr(
        calibration,
        "choose_workers",
        lambda peak, **kwargs: choose_workers(
            peak, **kwargs, available_bytes=16 * 1024**3, total_bytes=16 * 1024**3
        ),
    )
    config, batch, b = tiny()
    config = config.model_copy(
        update={
            "training": config.training.model_copy(
                update={"epoch_grid": (1, 2), "lr_grid": (1e-3,), "weight_decay_grid": (1e-4,)}
            ),
            "calibration": config.calibration.model_copy(
                update={"calib_seeds": (0, 1), "n_jobs": 1}
            ),
            "models": config.models.model_copy(
                update={"excluded": tuple(name for name in MODEL_NAMES if name != "linear")}
            ),
        }
    )
    data = calibration.CalibrationInputs(batch, batch, b, {})
    monkeypatch.setattr(calibration, "prepare_calibration", lambda *args: data)
    output = tmp_path / "calibration.json"
    report = calibration.write_training_calibration(None, config, 0.5, output)
    assert set(report["selected"]) == {"linear"}
    assert {
        k: report["execution"][k]
        for k in ("workers", "torch_threads_per_worker", "device", "dtype")
    } == {
        "workers": 1,
        "torch_threads_per_worker": 1,
        "device": "cpu",
        "dtype": "float64",
    }
    assert len(report["grid"]) == 2 and len(report["trajectories"]) == 2
    assert len(list((tmp_path / "trajectories").glob("*.json"))) == 2
    assert all(
        [p["epochs"] for p in row["checkpoints"]] == [1, 2] for row in report["trajectories"]
    )
    with pytest.raises(FileExistsError):
        calibration.write_training_calibration(None, config, 0.5, output)
