"""Check one saved cheap dev trajectory under the amended worker setup, never replacing it."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed, parallel_config

from aatc.config import CPU_THREADS, load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.calibration import prepare_calibration
from aatc.training.trainer import train_checkpoints


def replay(record, data, config, lambda_):
    model, points = train_checkpoints(
        record["model"],
        data.b_star,
        data.train,
        data.validation,
        config,
        lambda_=lambda_,
        seed=record["seed"],
        lr=record["lr"],
        weight_decay=record["weight_decay"],
    )
    return {
        "checkpoints": [asdict(point) for point in points],
        "torch_threads": torch.get_num_threads(),
        "devices": sorted({str(p.device) for p in model.parameters()}),
        "dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "pid": os.getpid(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = json.loads(Path("results/calibration/epochs.json").read_text(encoding="utf-8"))
    record = next(r for r in report["trajectories"] if r["model"] == "linear")
    config = load_protocol()
    data = prepare_calibration(load_snapshot(config.data.snapshot_dir), config, report["lambda"])
    with parallel_config(backend="loky", inner_max_num_threads=CPU_THREADS):
        result = Parallel(n_jobs=config.calibration.n_jobs)(
            [delayed(replay)(record, data, config, report["lambda"])]
        )[0]
    expected = np.array(
        [[p["train_loss"], p["val_loss"]] for p in record["checkpoints"]], dtype=np.float64
    )
    actual = np.array(
        [[p["train_loss"], p["val_loss"]] for p in result["checkpoints"]], dtype=np.float64
    )
    passed = (
        [p["epochs"] for p in record["checkpoints"]] == [p["epochs"] for p in result["checkpoints"]]
        and expected.tobytes() == actual.tobytes()
        and result["torch_threads"] == CPU_THREADS
        and result["devices"] == ["cpu"]
        and result["dtypes"] == ["torch.float64"]
    )
    evidence = {
        "purpose": "human-authorized execution reproducibility check; no selection or overwrite",
        "workers": config.calibration.n_jobs,
        "saved_trajectory": record,
        "replayed": result,
        "bit_identical": passed,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps({"workers": config.calibration.n_jobs, "bit_identical": passed}))
    if not passed:
        raise SystemExit("STOP: worker replay differs from the saved trajectory")


if __name__ == "__main__":
    main()
