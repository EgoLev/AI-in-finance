"""One exploratory walk-forward comparison after expanded development confirmation."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from course_candidate_benchmark import EXECUTION, holding_rf, ridge_allocations
from course_evaluation import bootstrap_scores, timing_record
from course_expanded import DETERMINISTIC, PLAN, allocation_metrics, fit_policy
from course_monitor import forward_chunks
from course_regularisation import write_json
from course_resources import design_fingerprint

from aatc.config import BOOTSTRAP_CI_QUANTILES, load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.inference import stationary_indices
from aatc.models.static import equal_weight
from aatc.portfolio.simulator import combine, simulate
from aatc.training.trainer import seed_ensemble
from aatc.walkforward import prepare_fold, prepare_market, t10_lock

LEDGER = Path("course/regularisation/results/walkforward_splits.csv")
RATES = Path("course/regularisation/benchmarks/mac_arm64.json")


def freeze_inputs(run: Path) -> tuple[dict, dict]:
    stage1 = json.loads((run / "screening.json").read_text())
    stage2 = json.loads((run / "confirmation.json").read_text())
    expected = {
        **design_fingerprint(load_protocol()),
        "plan_sha256": sha256(PLAN.read_bytes()).hexdigest(),
    }
    if stage1["design"] != expected or stage2["design"] != expected:
        raise ValueError("The development environment or plan changed.")
    winner = stage2["winner"]
    if winner is None or winner != stage1["winner"]:
        raise ValueError("The predeclared confirmation gate has no winner.")
    if set(stage2["frozen_annual_epochs"]) != {"reference", winner}:
        raise ValueError("The matched annual horizons have not been frozen.")
    return stage1, stage2


def estimate(stage1: dict, stage2: dict) -> float:
    """Extrapolate sequential kernel time over the archived fold sizes."""
    rates = json.loads(RATES.read_text())["timings"][2:]
    sizes = pd.read_csv(LEDGER, usecols=["training_weeks"])["training_weeks"]
    seconds = rates[0]["seconds_per_epoch"] + (sizes - rates[0]["training_rows"]) * (
        rates[1]["seconds_per_epoch"] - rates[0]["seconds_per_epoch"]
    ) / (rates[1]["training_rows"] - rates[0]["training_rows"])
    timing = stage1["results"]["2011"]
    reference = timing["reference"]["0"]["ten_epoch_probe_seconds"]
    total = 0.0
    for label, horizons in stage2["frozen_annual_epochs"].items():
        if label not in DETERMINISTIC:
            observed = timing[label]["0"]["ten_epoch_probe_seconds"]
            total += seconds.sum() * sum(horizons.values()) * observed / reference
    return float(total)


def evaluate(run: Path) -> None:
    stage1, stage2 = freeze_inputs(run)
    status = run / "annual.json"
    if status.exists():
        print(status.read_text())
        return
    seconds = estimate(stage1, stage2)
    print(f"Estimated fresh annual fits: {seconds / 60:.1f} minutes before fold setup.", flush=True)
    config = load_protocol()
    assert config.training.lambda_ is not None
    winner = stage2["winner"]
    # No historical feature or outcome construction occurs before the successful gate.
    prepared = prepare_market(load_snapshot(config.data.snapshot_dir), config)
    columns = [
        i
        for i, name in enumerate(prepared.daily.columns)
        if name.endswith(("_mom63", "_mom126", "_vol63"))
    ]
    archived = pd.read_csv("results/final/allocations.csv", parse_dates=["execution"])
    static = archived.loc[archived.policy == "static_optimal"].set_index("execution")
    started = perf_counter()
    positions = {label: [] for label in ("reference", winner, "equal_sleeves", "static_anchor")}
    schedules = []
    for year in range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1):
        fold = prepare_fold(prepared, config, year)
        timing_record(fold, prepared.daily, config)
        schedules.append(fold.test_schedule)
        archived_weights = static.loc[fold.test_schedule.execution, ["A", "B", "C"]].to_numpy()
        np.testing.assert_allclose(
            archived_weights,
            np.broadcast_to(archived_weights[0], archived_weights.shape),
            rtol=0,
            atol=1e-12,
        )
        # Archived anchors were fitted on these exact time-purged folds.
        anchor = torch.tensor(archived_weights[0]).log()
        n = len(fold.test[0])
        positions["equal_sleeves"].append(equal_weight(n))
        positions["static_anchor"].append(anchor.softmax(-1).expand(n, -1))
        rf = holding_rf(
            prepared.market, fold.train_schedule.decision.dt.strftime("%Y-%m-%d").tolist(), config
        )
        for label, horizons in stage2["frozen_annual_epochs"].items():
            members = []
            for seed, epochs in horizons.items():
                path = run / f"annual_{year}_{label}_{seed}.npy"
                ckpt = path.with_suffix(".pt")
                if path.exists():
                    alloc = torch.from_numpy(np.load(path, allow_pickle=False))
                else:
                    if label in DETERMINISTIC:
                        torch.set_num_threads(EXECUTION.threads)
                        alloc = ridge_allocations(
                            fold.train, fold.test, anchor, columns, ridge=label == "ridge"
                        )
                    elif epochs:
                        model, _ = fit_policy(
                            label,
                            anchor,
                            fold.train,
                            None,
                            columns,
                            rf,
                            None,
                            config,
                            ckpt,
                            epochs,
                            int(seed),
                        )
                        model.eval()
                        x = fold.test[0]
                        if label == "reduced_features":
                            x = x[..., columns]
                        with torch.no_grad():
                            alloc = forward_chunks(model, x, EXECUTION.chunk_size)
                    else:
                        baseline = (
                            torch.zeros_like(anchor) if label == "restricted_equal" else anchor
                        )
                        alloc = baseline.softmax(-1).expand(n, -1)
                    temp = path.with_suffix(".tmp")
                    with temp.open("wb") as handle:
                        np.save(handle, alloc.numpy(), allow_pickle=False)
                    temp.replace(path)
                    ckpt.unlink(missing_ok=True)
                    print(f"Annual {year} {label} seed {seed}: complete", flush=True)
                members.append(alloc)
            positions[label].append(seed_ensemble(members))
    schedule = pd.concat(schedules)
    if not np.array_equal(schedule.exit.to_numpy()[:-1], schedule.execution.to_numpy()[1:]):
        raise ValueError("Historical holdings must stitch continuously")
    rows = schedule.index.to_numpy(copy=True)
    q, r = prepared.Q[rows], prepared.R[rows]
    rf = holding_rf(prepared.market, schedule.decision.dt.strftime("%Y-%m-%d").tolist(), config)
    metrics, returns = {}, schedule[["decision", "execution", "exit"]].reset_index(drop=True)
    for label, parts in positions.items():
        alloc = torch.cat(parts)
        metrics[label] = allocation_metrics(alloc, q, r, rf, config)
        net = simulate(combine(alloc, q), r, config.costs.kappa_bps_primary / 10000)
        returns[label] = net.net_returns.numpy()
    bootstrap = config.evaluation.bootstrap
    draws = stationary_indices(len(schedule), bootstrap.draws, bootstrap.mean_block, bootstrap.seed)
    rf_np = rf.numpy()
    paired = bootstrap_scores(returns[winner].to_numpy(), rf_np, draws, config)
    paired -= bootstrap_scores(returns["reference"].to_numpy(), rf_np, draws, config)
    intervals = np.quantile(paired, BOOTSTRAP_CI_QUANTILES, axis=0)
    returns.to_csv(run / "annual_returns.csv", index=False)
    result = {
        "historical_window": "previously examined; exploratory",
        "confirmation_sha256": sha256((run / "confirmation.json").read_bytes()).hexdigest(),
        "winner": winner,
        "weeks": len(schedule),
        "folds": len(schedules),
        "annualization": config.evaluation.annualization,
        "metrics": metrics,
        "paired_95_ci_sharpe": intervals[:, 0].tolist(),
        "paired_95_ci_annualized_mv": intervals[:, 1].tolist(),
        "estimated_fresh_fit_seconds": seconds,
        "elapsed_seconds": perf_counter() - started,
    }
    write_json(status, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_run", type=Path)
    parser.add_argument("--estimate", action="store_true")
    arguments = parser.parse_args()
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        if arguments.estimate:
            print(f"{estimate(*freeze_inputs(arguments.development_run)) / 60:.1f} fit minutes")
        else:
            evaluate(arguments.development_run)
