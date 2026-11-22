"""Independent read-only T10 audit; no status script, fitting, or run publication calls."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aatc.config import load_protocol, protocol_sha256
from aatc.data.snapshot import load_snapshot
from aatc.models.static import passive_weights
from aatc.portfolio.simulator import SimResult, combine, simulate
from aatc.training.trainer import seed_ensemble
from aatc.walkforward import SCRATCH_RUN, market_hash, read_npz

RUN = "20261120T214021068584Z_3b073a5"
MODELS = ("linear", "mlp", "transformer", "linear_flat")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))  # type: ignore[no-any-return]


def inventory(root: Path) -> dict[str, tuple[str, int]]:
    return {
        p.relative_to(root).as_posix(): (digest(p), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def audit() -> dict[str, Any]:
    """Check published OOS arrays after completion, without recomputing any learned model."""
    torch.set_num_threads(1)
    root = Path("results/runs") / RUN
    before = inventory(root)
    config = load_protocol()
    manifest, completion = load(root / "manifest.json"), load(root / "completion.json")
    assert (
        manifest["protocol_hash"]
        == protocol_sha256()
        == Path("configs/protocol.lock").read_text("utf-8").strip()
    )
    assert manifest["config"] == config.model_dump(mode="json", by_alias=True)
    assert manifest["data_hash"] == market_hash(load_snapshot(config.data.snapshot_dir))
    assert not manifest["dirty"] and not manifest["synthetic"]
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    assert completion["years"] == years
    assert {p.name for p in (root / "folds").iterdir()} == set(map(str, years))
    verified_hashes = 0

    def hashes(folder: Path, record: dict[str, Any]) -> None:
        nonlocal verified_hashes
        for name, expected in record["artifact_hashes"].items():
            assert digest(folder / name) == expected, str(folder / name)
            verified_hashes += 1

    hashes(root, completion)
    data, targets, allocations, fold_records = [], [], [], []
    spy_weight = load(Path("results/calibration/lambda.json"))["risk_matched_spy_weight"]
    for year in years:
        fold = root / f"folds/{year}"
        record = load(fold / "complete.json")
        hashes(fold, record)
        assert set(record["artifact_hashes"]) == {
            p.relative_to(fold).as_posix()
            for p in fold.rglob("*")
            if p.is_file() and p.name != "complete.json"
        }
        test, alloc, positions = [
            read_npz(fold / f"{name}.npz") for name in ("test", "allocations", "positions")
        ]
        n = len(test["R"])
        assert n == record["test_rows"]
        assert (pd.DatetimeIndex(test["execution"]).year == year).all()
        assert pd.Timestamp(record["train_last_exit"]) <= pd.Timestamp(record["train_end"])
        assert pd.Timestamp(record["train_end"]).year == year - 1
        assert {p.name for p in (fold / "seeds").iterdir()} == {
            f"{model}_{seed}.npz" for model in MODELS for seed in config.training.seeds
        }
        for model in MODELS:
            members = []
            for seed in config.training.seeds:
                saved = read_npz(fold / f"seeds/{model}_{seed}.npz")
                value = saved["allocations"]
                assert value.dtype == np.float64 and value.shape == (n, 3)
                assert np.isfinite(value).all() and (value >= 0).all()
                np.testing.assert_allclose(value.sum(-1), 1, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(value, alloc[f"{model}_seed_{seed}"])
                timing = next(
                    t for t in record["seed_timings"] if (t["model"] == model and t["seed"] == seed)
                )
                assert float(saved["seconds"]) == timing["seconds"]
                assert int(saved["peak_bytes"]) == timing["peak_bytes"]
                members.append(torch.tensor(value))
            np.testing.assert_array_equal(
                seed_ensemble(members).numpy(), alloc[f"{model}_ensemble"]
            )
        anchor = load(fold / "anchor.json")["allocation"]
        np.testing.assert_array_equal(alloc["static_optimal"], np.tile(anchor, (n, 1)))
        np.testing.assert_array_equal(alloc["ew"], np.full((n, 3), 1 / 3))
        for name, value in alloc.items():
            np.testing.assert_array_equal(
                combine(torch.tensor(value), torch.tensor(test["Q"])).numpy(), positions[name]
            )
        for i, name in enumerate(("A", "B", "C")):
            np.testing.assert_array_equal(positions[f"sleeve_{name}"], test["Q"][:, i])
        for name in ("spy", "60_40", "risk_matched"):
            np.testing.assert_array_equal(positions[name], passive_weights(n, name, spy_weight))
        data.append(test)
        targets.append(positions)
        allocations.append(alloc)
        fold_records.append(record)
    stitched = read_npz(root / "stitched/data.npz")
    for key, value in stitched.items():
        np.testing.assert_array_equal(value, np.concatenate([d[key] for d in data]))
    assert len(stitched["R"]) == completion["periods"]
    assert np.all(stitched["execution"][1:] > stitched["execution"][:-1])
    np.testing.assert_array_equal(stitched["exit"][:-1], stitched["execution"][1:])
    assert np.all(stitched["decision"] < stitched["execution"])
    assert np.all(stitched["execution"] < stitched["exit"])
    assert pd.Timestamp(stitched["exit"][-1]) <= pd.Timestamp(config.data.cutoff)
    positions = read_npz(root / "stitched/positions.npz")
    for name, value in positions.items():
        np.testing.assert_array_equal(value, np.concatenate([t[name] for t in targets]))
        replay = simulate(
            torch.tensor(value), torch.tensor(stitched["R"]), config.costs.kappa_bps_primary / 10000
        )
        saved = read_npz(root / f"stitched/returns/{name}.npz")
        for field in fields(SimResult):
            np.testing.assert_array_equal(saved[field.name], getattr(replay, field.name).numpy())
    check = load(root / "checks/fold2013.json")
    reference = root.parent / SCRATCH_RUN
    for model in MODELS:
        for seed in config.training.seeds:
            relative = f"folds/2013/seeds/{model}_{seed}.npz"
            actual, expected = [read_npz(p / relative)["allocations"] for p in (root, reference)]
            assert actual.dtype == expected.dtype and actual.shape == expected.shape
            assert actual.tobytes(order="C") == expected.tobytes(order="C")
            assert (
                hashlib.sha256(actual.tobytes()).hexdigest()
                == check["allocation_sha256"][f"{model}_{seed}"]
            )
    assert check["passed"] and check["reference_run_id"] == SCRATCH_RUN
    sessions = []
    for start in sorted(
        (root / "sessions").glob("*/start.json"), key=lambda p: load(p)["start_utc"]
    ):
        row = {"session_id": start.parent.name, **load(start)}
        for name in ("end", "recovered"):
            if (start.parent / f"{name}.json").exists():
                row[name] = load(start.parent / f"{name}.json")
        row["fold_plans"] = {p.stem: load(p) for p in (start.parent / "folds").glob("*.json")}
        sessions.append(row)
    assert before == inventory(root), "audit modified immutable run"
    return {
        "run_id": RUN,
        "manifest": manifest,
        "completion": completion,
        "verified": {
            "folds": len(years),
            "models": list(MODELS),
            "seeds_per_model": len(config.training.seeds),
            "jobs": 560,
            "hashes": verified_hashes,
            "continuous_paths": len(positions),
            "periods": len(stitched["R"]),
            "fold2013_byte_comparisons": 40,
            "run_bytes_and_mtimes_unchanged": True,
        },
        "sessions": sessions,
        "audit_note": (
            "No fitting; raw seed/ensemble/target checks and exact continuous simulator replay."
        ),
        "run_inventory_sha256": hashlib.sha256(
            json.dumps(before, sort_keys=True).encode()
        ).hexdigest(),
        "audit_utc": datetime.now().astimezone().isoformat(),
    }


if __name__ == "__main__":
    summary = audit()
    output = Path("results/t10_manifest_summary.json")
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary["verified"]))
