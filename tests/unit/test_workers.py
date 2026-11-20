"""CPU worker count is an execution setting and cannot change learned allocations."""

import pytest
import torch
from joblib import Parallel, delayed, parallel_config

from aatc.config import CPU_THREADS, load_protocol
from aatc.training.trainer import predict, train_model

pytestmark = pytest.mark.unit


def fit(seed):
    rng = torch.Generator().manual_seed(8)
    x = torch.randn((6, 60, 35), generator=rng, dtype=torch.float64)
    Q = torch.eye(4, dtype=torch.float64)[:3].expand(6, -1, -1).clone()
    R = torch.randn((6, 4), generator=rng, dtype=torch.float64) * 0.02
    model = train_model(
        "transformer",
        torch.zeros(3, dtype=torch.float64),
        x,
        Q,
        R,
        load_protocol(),
        lambda_=0.5,
        epochs=3,
        seed=seed,
    )
    assert torch.get_num_threads() == 1
    assert all(p.device.type == "cpu" and p.dtype == torch.float64 for p in model.parameters())
    return predict(model, x)


def test_worker_count_cannot_change_model_allocations():
    with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
        serial = Parallel(n_jobs=1)(delayed(fit)(seed) for seed in (0, 1))
        parallel = Parallel(n_jobs=2)(delayed(fit)(seed) for seed in (0, 1))
    assert all(torch.equal(a, b) for a, b in zip(serial, parallel, strict=True))
