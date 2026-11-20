"""Full synthetic walk-forward, worker equivalence, immutable resume and golden accounting."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aatc import walkforward as wf
from aatc.config import load_protocol
from aatc.portfolio.simulator import simulate

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def array_hashes(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*.npz")
    }


def test_full_mini_one_two_workers_resume_ensembles_and_golden(tmp_path, monkeypatch, request):
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    original_workers = wf.choose_workers
    monkeypatch.setattr(
        wf,
        "choose_workers",
        lambda peak, **kwargs: original_workers(
            peak, **{**kwargs, "available_bytes": 16 * 1024**3, "total_bytes": 16 * 1024**3}
        ),
    )
    root = tmp_path / "runs"
    serial_id = wf.run_walkforward(root=root, synthetic=True, workers=1)
    parallel_id = wf.run_walkforward(root=root, synthetic=True, workers=2, fold=2013)
    first_hashes = array_hashes(root / parallel_id)
    wf.run_walkforward(root=root, synthetic=True, workers=2, resume=parallel_id, fold=2014)
    wf.run_walkforward(root=root, synthetic=True, workers=2, resume=parallel_id, fold=2015)
    assert all(
        array_hashes(root / parallel_id)[key] == value for key, value in first_hashes.items()
    )
    config = load_protocol()
    anchors = []
    for year in (2013, 2014, 2015):
        a = root / serial_id / f"folds/{year}"
        b = root / parallel_id / f"folds/{year}"
        left, right = wf.read_npz(a / "allocations.npz"), wf.read_npz(b / "allocations.npz")
        assert left.keys() == right.keys()
        assert all(np.array_equal(left[k], right[k]) for k in left)
        assert not any("lstm" in key or "mlp_flat" in key for key in left)
        for name in ("linear", "mlp", "transformer", "linear_flat"):
            assert np.array_equal(
                left[f"{name}_ensemble"], (left[f"{name}_seed_0"] + left[f"{name}_seed_1"]) / 2
            )
        one = json.loads((a / "complete.json").read_text())
        two = json.loads((b / "complete.json").read_text())
        assert one["execution"]["workers"] == 1 and two["execution"]["workers"] == 2
        assert one["train_last_exit"] <= one["train_end"] < f"{year}-01-01"
        anchors.append(json.loads((a / "anchor.json").read_text())["logits"])
    assert anchors[0] != anchors[1] != anchors[2]
    manifest = json.loads((root / serial_id / "manifest.json").read_text())
    for key in (
        "git_sha",
        "dirty",
        "protocol_hash",
        "data_hash",
        "versions",
        "seeds",
        "wall_seconds",
    ):
        assert key in manifest
    assert manifest["synthetic"] and manifest["seeds"] == [0, 1]
    assert manifest["execution"]["device"] == "cpu"
    assert manifest["execution"]["workers"] == 1
    complete = json.loads((root / serial_id / "completion.json").read_text())
    assert complete["years"] == [2013, 2014, 2015] and complete["wall_seconds"] > 0
    assert complete["wall_seconds"] >= complete["fold_fit_seconds"]
    assert set(complete["workers_by_fold"].values()) == {1}
    positions = wf.read_npz(root / serial_id / "stitched/positions.npz")
    data = wf.read_npz(root / serial_id / "stitched/data.npz")
    assert np.array_equal(data["exit"][:-1], data["execution"][1:])
    golden = {}
    for name, weights in positions.items():
        expected = simulate(
            torch.tensor(weights), torch.tensor(data["R"]), config.costs.kappa_bps_primary / 10000
        )
        actual = wf.read_npz(root / serial_id / f"stitched/returns/{name}.npz")
        np.testing.assert_array_equal(actual["net_returns"], expected.net_returns.numpy())
        # Each fold boundary retains the previous portfolio's drift, not another free initial trade.
        assert len(actual["turnover"]) == len(data["R"])
        golden[name] = {
            "mean_net": float(actual["net_returns"].mean()),
            "std_net": float(actual["net_returns"].std(ddof=1)),
            "final_wealth": float(actual["wealth"][-1]),
            "mean_turnover": float(actual["turnover"].mean()),
        }
    path = Path("tests/golden/mini_metrics.json")
    if request.config.getoption("--update-golden"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(golden, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    expected_golden = json.loads(path.read_text(encoding="utf-8"))
    assert golden.keys() == expected_golden.keys()
    for name in golden:
        for metric in golden[name]:
            assert golden[name][metric] == pytest.approx(
                expected_golden[name][metric], abs=1e-9, rel=0
            )
    saved = array_hashes(root / serial_id)

    def no_refit(*args, **kwargs):
        raise AssertionError("completed run must not be retrained")

    monkeypatch.setattr(wf, "run_fold", no_refit)
    assert wf.run_walkforward(root=root, resume=serial_id, synthetic=True) == serial_id
    assert saved == array_hashes(root / serial_id)
    monkeypatch.setattr(wf, "repository_state", lambda: ("changed", False))
    with pytest.raises(ValueError, match="provenance"):
        wf.run_walkforward(root=root, resume=serial_id, synthetic=True)
