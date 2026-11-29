"""Run the bounded two-fold screen. This entry point never evaluates the test period."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from course_candidate_benchmark import (
    EXECUTION,
    NEURAL,
    fit_candidate,
    holding_rf,
    ridge_allocations,
)
from course_monitor import forward_chunks
from course_regularisation import PATIENCE, write_json
from course_resources import design_fingerprint

from aatc.config import Protocol, load_protocol
from aatc.data.development import development_market
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.calibration import CalibrationInputs, prepare_calibration
from aatc.features.daily import daily_features
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import mean_variance
from aatc.walkforward import t10_lock

EPOCH_CAP = 80
MIN_IMPROVEMENT = 0.00005
POLICIES = ("reference", *NEURAL, "ridge")
PLAN = Path("docs/plans/course-priority-screen.md")


def evaluate_candidate(
    path: Path,
    label: str,
    seed: int,
    inputs: CalibrationInputs,
    columns: list[int],
    train_rf: torch.Tensor,
    val_rf: torch.Tensor,
    config: Protocol,
) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    assert config.training.lambda_ is not None
    started = perf_counter()
    checkpoint = path.with_suffix(".pt")
    history = []
    best_epoch = None
    if label == "ridge":
        alloc = ridge_allocations(inputs.train, inputs.validation, inputs.b_star, columns)
    else:
        model, monitor, validation = fit_candidate(
            label,
            inputs.b_star,
            inputs.train,
            inputs.validation,
            columns,
            train_rf,
            config,
            checkpoint,
            EPOCH_CAP,
            seed,
        )
        best_epoch = monitor.best_epoch
        history = [asdict(point) for point in monitor.history]
        model.eval()
        with torch.no_grad():
            alloc = forward_chunks(model, validation[0], EXECUTION.chunk_size)
    q, r = inputs.validation[1:]
    net = simulate(combine(alloc, q), r, config.costs.kappa_bps_primary / 10000)
    excess = net.net_returns - val_rf
    loss = float(mean_variance(net, config.training.lambda_, 0))
    outcome = {
        "loss": loss,
        "net_sharpe": float(excess.mean() / excess.std()) * config.evaluation.annualization**0.5,
        "mean_turnover": float(net.turnover.mean()),
        "restored_epoch": best_epoch,
        "last_epoch": history[-1]["epochs"] if history else None,
        "seconds": perf_counter() - started,
        "epoch_history": history,
    }
    if best_epoch is not None and abs(loss - history[best_epoch]["val_loss"]) > 1e-12:
        raise ValueError("Restored validation checkpoint does not reproduce its saved loss.")
    write_json(path, outcome)
    checkpoint.unlink(missing_ok=True)
    return outcome


def validation_folds(config: Protocol):
    assert config.training.lambda_ is not None
    market = development_market(load_snapshot(config.data.snapshot_dir), config)
    names = daily_features(market, config).columns
    columns = [i for i, name in enumerate(names) if name.endswith(("_mom63", "_mom126", "_vol63"))]
    for year in (2011, 2012):
        split = config.calibration.model_copy(
            update={
                "dev_train_end": config.calibration.dev_train_end.replace(year=year - 1),
                "dev_end": config.calibration.dev_end.replace(year=year),
            }
        )
        fold = config.model_copy(update={"calibration": split})
        inputs = prepare_calibration(market, fold, config.training.lambda_)
        train_rf = holding_rf(market, inputs.metadata["train_decisions"], config)
        val_rf = holding_rf(market, inputs.metadata["validation_decisions"], config)
        yield year, inputs, columns, train_rf, val_rf


def screen(root: Path) -> None:
    config = load_protocol()
    assert config.training.lambda_ is not None
    provenance = {
        **design_fingerprint(config),
        "plan_sha256": sha256(PLAN.read_bytes()).hexdigest(),
        "execution": asdict(EXECUTION),
        "epoch_cap": EPOCH_CAP,
        "patience": PATIENCE,
        "seed": 0,
        "min_improvement": MIN_IMPROVEMENT,
    }
    key = sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()[:16]
    run = root / key
    manifest = run / "screening.json"
    if manifest.exists():
        print(manifest.read_text())
        return
    run.mkdir(parents=True, exist_ok=True)
    by_year = {}
    for year, inputs, columns, train_rf, val_rf in validation_folds(config):
        outcomes = {}
        for label in POLICIES:
            path = run / f"{year}_{label}.json"
            if path.exists():
                outcomes[label] = json.loads(path.read_text())
                continue
            outcomes[label] = evaluate_candidate(
                path, label, 0, inputs, columns, train_rf, val_rf, config
            )
            print(f"{year} {label}: completed", flush=True)
        by_year[str(year)] = {
            "train_weeks": len(inputs.train[0]),
            "validation_weeks": len(inputs.validation[0]),
            "train_last_exit": inputs.metadata["train_last_exit"],
            "validation_last_exit": inputs.metadata["validation_last_exit"],
            "outcomes": {
                label: {key: value for key, value in row.items() if key != "epoch_history"}
                for label, row in outcomes.items()
            },
        }
    comparisons = {}
    for policy in POLICIES[1:]:
        improvements = {
            year: fold["outcomes"]["reference"]["loss"] - fold["outcomes"][policy]["loss"]
            for year, fold in by_year.items()
        }
        average = sum(improvements.values()) / len(improvements)
        comparisons[policy] = {
            "improvement_by_year": improvements,
            "mean_improvement": average,
            "passes": min(improvements.values()) > 0 and average >= MIN_IMPROVEMENT,
        }
    passing = [name for name, comparison in comparisons.items() if comparison["passes"]]
    promoted = max(passing, key=lambda name: comparisons[name]["mean_improvement"], default=None)
    result = {
        "provenance": provenance,
        "folds": by_year,
        "comparisons": comparisons,
        "promoted_to_development_confirmation": promoted,
    }
    write_json(manifest, result)
    print(json.dumps(result, indent=2))


def confirm(root: Path) -> None:
    """Check the sole Stage 1 winner using two additional development seeds."""
    matches = list(root.glob("*/screening.json"))
    if len(matches) != 1:
        raise ValueError("Select an output directory with exactly one completed Stage 1 screen.")
    stage1_path = matches[0]
    stage1 = json.loads(stage1_path.read_text())
    challenger = stage1["promoted_to_development_confirmation"]
    if challenger is None:
        print("No Stage 1 candidate passed.")
        return
    output = stage1_path.parent / "confirmation.json"
    if output.exists():
        print(output.read_text())
        return
    config = load_protocol()
    for field, value in design_fingerprint(config).items():
        if stage1["provenance"][field] != value:
            raise ValueError(f"Stage 1 environment changed: {field}")
    if stage1["provenance"]["plan_sha256"] != sha256(PLAN.read_bytes()).hexdigest():
        raise ValueError("The Stage 1 plan has changed.")
    results, improvements = {}, {}
    for year, inputs, columns, train_rf, val_rf in validation_folds(config):
        year_key = str(year)
        rows = {}
        for label in ("reference", challenger):
            original = stage1["folds"][year_key]["outcomes"][label]
            trials = {"0": original}
            for seed in (1, 2):
                if label == "ridge":
                    continue
                row = evaluate_candidate(
                    output.parent / f"{year}_{label}_seed{seed}.json",
                    label,
                    seed,
                    inputs,
                    columns,
                    train_rf,
                    val_rf,
                    config,
                )
                trials[str(seed)] = {k: v for k, v in row.items() if k != "epoch_history"}
                print(f"{year} {label} seed {seed}: completed", flush=True)
            rows[label] = trials
        results[year_key] = rows
        means = {
            label: sum(row["loss"] for row in trials.values()) / len(trials)
            for label, trials in rows.items()
        }
        improvements[year_key] = means["reference"] - means[challenger]
    average = sum(improvements.values()) / len(improvements)
    passed = min(improvements.values()) > 0 and average >= MIN_IMPROVEMENT
    frozen = {}
    if passed:
        first, second = results["2011"], results["2012"]
        for label in ("reference", challenger):
            if label == "ridge":
                frozen[label] = {"deterministic": True}
                continue
            frozen[label] = {
                seed: (row["restored_epoch"] + second[label][seed]["restored_epoch"]) // 2
                for seed, row in first[label].items()
            }
    result = {
        "stage1_sha256": sha256(stage1_path.read_bytes()).hexdigest(),
        "challenger": challenger,
        "development_outcomes": results,
        "improvement_by_year": improvements,
        "mean_improvement": average,
        "passes": passed,
        "frozen_annual_epochs": frozen,
    }
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("results/cache/course_regularisation/priority_screen")
    )
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        if args.confirm:
            confirm(args.output)
        else:
            screen(args.output)
