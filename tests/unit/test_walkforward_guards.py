"""Frozen provenance and atomic immutable publication guards."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from typer.testing import CliRunner

from aatc import walkforward as wf
from aatc.cli import app
from aatc.config import load_protocol, protocol_sha256
from aatc.features.normalizer import Normalizer

pytestmark = pytest.mark.unit


def test_draft_and_changed_lock_are_rejected(tmp_path):
    path = tmp_path / "protocol.yaml"
    raw = yaml.safe_load(Path("configs/protocol.yaml").read_text(encoding="utf-8"))
    raw["frozen"] = False
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen"):
        wf.check_protocol(path)
    raw["frozen"] = True
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="lock"):
        wf.check_protocol(path)
    path.with_suffix(".lock").write_text("wrong", encoding="utf-8")
    with pytest.raises(ValueError, match="lock"):
        wf.check_protocol(path)
    path.with_suffix(".lock").write_text(protocol_sha256(path), encoding="utf-8")
    assert wf.check_protocol(path)[1] == protocol_sha256(path)


def test_dirty_git_prevents_data_loading_and_cli_fitting(monkeypatch):
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", True))
    with pytest.raises(ValueError, match="clean git"):
        wf.run_walkforward()
    result = CliRunner().invoke(app, ["walkforward"])
    assert result.exit_code != 0 and "clean git" in result.output


def test_exclusive_atomic_json_and_array_publication(tmp_path, monkeypatch):
    store = wf.RunStore(tmp_path / "run", tmp_path / "cache")
    store.json("record.json", {"value": 1})
    digest = hashlib.sha256((store.folder / "record.json").read_bytes()).hexdigest()
    store.json("record.json", {"value": 1})
    with pytest.raises(ValueError, match="immutable"):
        store.json("record.json", {"value": 2})
    assert hashlib.sha256((store.folder / "record.json").read_bytes()).hexdigest() == digest
    store.npz("arrays.npz", {"x": np.array([1.0, 2.0])})
    store.npz("arrays.npz", {"x": np.array([1.0, 2.0])})
    with pytest.raises(ValueError, match="immutable"):
        store.npz("arrays.npz", {"x": np.array([2.0, 3.0])})
    with pytest.raises(FileExistsError):
        store.publish("record.json", b"different")
    assert json.loads((store.folder / "record.json").read_text())["value"] == 1

    def fail(*args):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(wf.os, "link", fail)
    with pytest.raises(OSError):
        store.publish("incomplete.json", b"complete bytes")
    assert not (store.folder / "incomplete.json").exists()
    assert not list(store.staging.iterdir())


def test_invalid_fold_and_run_id(tmp_path, monkeypatch):
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    with pytest.raises(ValueError, match="registered test years"):
        wf.run_walkforward(root=tmp_path / "runs", synthetic=True, fold=2000)
    with pytest.raises(ValueError, match="invalid run id"):
        wf.run_walkforward(root=tmp_path / "runs", synthetic=True, resume="../outside")


def test_completed_seed_is_reused_without_training(tmp_path, monkeypatch):
    config = wf.mini_design(load_protocol())
    dates = pd.bdate_range("2012-01-02", periods=6)
    normalizer = Normalizer(pd.Series([0.0]), pd.Series([1.0]), 5.0)
    batch = (
        torch.zeros((6, 60, 35), dtype=torch.float64),
        torch.eye(4, dtype=torch.float64)[:3].expand(6, -1, -1).clone(),
        torch.ones((6, 4), dtype=torch.float64) * 0.001,
    )
    data = wf.FoldData(2013, dates[-1], batch, batch, pd.DataFrame(), pd.DataFrame(), normalizer)
    store = wf.RunStore(tmp_path / "run", tmp_path / "cache")
    before = wf._fit_seed("linear", 0, data, torch.zeros(3, dtype=torch.float64), config, store)

    def fail(*args, **kwargs):
        raise AssertionError("cached seed must not be retrained")

    monkeypatch.setattr(wf, "train_model", fail)
    assert (
        wf._fit_seed("linear", 0, data, torch.zeros(3, dtype=torch.float64), config, store)
        == before
    )


def test_runtime_gate_scales_rows_and_ram_before_eight_hour_comparison():
    first = {
        "train_rows": 100,
        "wall_seconds": 100.0,
        "execution": {"workers": 2, "available_bytes": 10 * 1024**3},
        "seed_timings": [
            {"model": "transformer", "seed": seed, "seconds": 90.0, "peak_bytes": 520 * 1024**2}
            for seed in (0, 1)
        ],
    }
    args = {"available_bytes": 10 * 1024**3, "total_bytes": 16 * 1024**3, "max_workers": 2}
    estimate = wf.estimate_runtime(first, {2013: 100, 2014: 200}, **args)
    assert estimate["estimated_seconds"] == pytest.approx(375.0)
    assert not estimate["hard_stop_over_8h"]
    with pytest.raises(MemoryError):
        wf.estimate_runtime(first, {2013: 100000}, **args)
    slow = {
        **first,
        "wall_seconds": 100000.0,
        "seed_timings": [{**r, "seconds": 90000.0} for r in first["seed_timings"]],
    }
    assert wf.estimate_runtime(slow, {2013: 100}, **args)["hard_stop_over_8h"]
