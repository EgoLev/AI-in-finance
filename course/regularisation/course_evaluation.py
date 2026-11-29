"""Single historical comparison after development locks the follow-up settings."""

from __future__ import annotations

import json
import os
import platform
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from course_monitor import Execution, fit_monitored, forward_chunks
from course_regularisation import Variant, variant_config, write_json
from course_resources import design_fingerprint, preflight

from aatc.config import BOOTSTRAP_CI_QUANTILES, Protocol, load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.inference import stationary_indices
from aatc.evaluation.metrics import paired_estimands, path_metrics
from aatc.evaluation.primary import risk_free
from aatc.models.static import equal_weight, fit_static, passive_weights
from aatc.portfolio.simulator import combine, simulate
from aatc.training.trainer import seed_ensemble, seed_everything
from aatc.walkforward import FoldData, prepare_fold, prepare_market


def evaluate_seed(
    path: Path,
    variant: Variant,
    epochs: int,
    seed: int,
    fold: FoldData,
    anchor: torch.Tensor,
    config: Protocol,
    execution: Execution,
) -> Path:
    if not path.exists():
        assert config.training.lambda_ is not None
        x, q, r = fold.train
        checkpoint_path = path.with_suffix(".pt")
        if epochs:
            model, _ = fit_monitored(
                variant.model,
                anchor,
                (x, q, r),
                None,
                variant_config(config, variant),
                lambda_=config.training.lambda_,
                epochs=epochs,
                seed=seed,
                lr=variant.lr,
                weight_decay=variant.decay,
                execution=execution,
                resume_path=checkpoint_path,
            )
            model.eval()
            with torch.no_grad():
                allocation = forward_chunks(model, fold.test[0], execution.chunk_size)
                average = forward_chunks(model, x, execution.chunk_size).mean(0)
        else:
            average = anchor.softmax(-1)
            allocation = average.expand(len(fold.test[0]), -1)
        staging = path.with_suffix(".tmp")
        with staging.open("wb") as handle:
            np.savez_compressed(handle, allocations=allocation.numpy(), average=average.numpy())
        os.replace(staging, path)
        checkpoint_path.unlink(missing_ok=True)
        print(f"Test fit: {variant.name}, {fold.year}, seed {seed}, {epochs} epochs", flush=True)
    return path


def timing_record(fold: FoldData, daily: pd.DataFrame, config: Protocol) -> dict[str, object]:
    """Check the training targets and normalizer precede the first decision of the test block."""
    first = fold.test_schedule.iloc[0]
    last_train_exit = fold.train_schedule["exit"].max()
    if not last_train_exit <= fold.train_end <= first.decision:
        raise ValueError("annual refit uses a label or input unknown at the first decision")
    if not fold.train_schedule.index.intersection(fold.test_schedule.index).empty:
        raise ValueError("annual training and test decisions overlap")
    rows = fold.test_schedule
    calendar = daily.index
    stops = calendar.get_indexer(rows["decision"])
    if not pd.DatetimeIndex(rows["execution"]).equals(calendar[stops + 1]):
        raise ValueError("executions must be the immediate next trading open")
    if not (rows["execution"] < rows["exit"]).all():
        raise ValueError("a test target has no forward holding period")
    n_inputs = config.features.lookback_days
    normalized = fold.normalizer.transform(daily)
    for row, stop in enumerate(stops):
        window = normalized.iloc[stop - n_inputs + 1 : stop + 1]
        np.testing.assert_array_equal(window.to_numpy(), fold.test[0][row].numpy())
    return {
        "year": fold.year,
        "training_weeks": len(fold.train_schedule),
        "test_weeks": len(rows),
        "last_training_exit": last_train_exit.date().isoformat(),
        "normalizer_cutoff": fold.train_end.date().isoformat(),
        "first_test_input": calendar[stops[0] - n_inputs + 1].date().isoformat(),
        "first_test_decision": first.decision.date().isoformat(),
        "first_test_execution": first.execution.date().isoformat(),
        "last_test_exit": rows.exit.max().date().isoformat(),
    }


def bootstrap_scores(
    returns: np.ndarray, rf: np.ndarray, indices: np.ndarray, config: Protocol
) -> np.ndarray:
    """Score common resamples in bounded chunks, keeping the archived resampling scheme."""
    assert config.training.lambda_ is not None
    scores = []
    for start in range(0, len(indices), 128):
        batch = indices[start : start + 128]
        scores.append(
            paired_estimands(
                returns[batch], rf[batch], config.evaluation.annualization, config.training.lambda_
            )
        )
    result = np.concatenate(scores)
    if not np.isfinite(result).all():
        raise ValueError("bootstrap metric undefined in at least one resample")
    return result


def evaluation(root: Path, execution: Execution) -> None:
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text())
    locked_hash = sha256(selection_path.read_bytes()).hexdigest()
    manifest_path = root / "test_manifest.json"
    config = load_protocol()
    design = design_fingerprint(config)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["selection_sha256"] == locked_hash
            and all(
                manifest[key] == design[key]
                for key in ("protocol_sha256", "snapshot_manifest_sha256")
            )
            and all(
                (root / name).exists()
                for name in (
                    "test_metrics.csv",
                    "test_paired_comparisons.csv",
                    "test_allocations.csv",
                    "test_weekly_returns.csv",
                    "walkforward_splits.csv",
                )
            )
        ):
            print(f"Reusing completed historical comparison in {root}.")
            return
        raise ValueError("Historical output has different settings or is incomplete")
    frozen = selection["frozen"]
    training = selection.get("training_design")
    if training is None:
        raise ValueError("The archived selection belongs with its completed historical results.")
    expected = {**design, "threads": execution.threads, "chunk_size": execution.chunk_size}
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError("Match the development environment, CPU threads and feature chunk size.")
    design = expected
    preflight(root, execution, training["epochs"], estimate=True)
    assert config.training.lambda_ is not None
    seed_everything(0)
    prepared = prepare_market(load_snapshot(), config)
    years = range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1)
    timing = []
    tables = []
    paths: dict[tuple[str, int], list[Path]] = {}
    archive_rows = pd.read_csv("results/final/weekly_returns.csv", parse_dates=[0, 1, 2])
    archived_alloc = pd.read_csv("results/final/allocations.csv", parse_dates=["execution"])
    design_key = sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    root_cache = Path("results/cache/course_regularisation") / locked_hash / design_key
    root_cache.mkdir(parents=True, exist_ok=True)
    for year in years:
        fold = prepare_fold(prepared, config, year)
        timing.append(timing_record(fold, prepared.daily, config))
        tables.append(fold.test_schedule[["decision", "execution", "exit"]])
        anchor_path = root_cache / f"{year}_anchor.npy"
        if not anchor_path.exists():
            anchor = fit_static(fold.train[1], fold.train[2], config, config.training.lambda_)
            staging = anchor_path.with_suffix(".tmp")
            with staging.open("wb") as handle:
                np.save(handle, anchor.numpy(), allow_pickle=False)
            staging.replace(anchor_path)
        else:
            anchor = torch.from_numpy(np.load(anchor_path, allow_pickle=False))
        prior = archived_alloc.loc[
            (archived_alloc.policy == "static_optimal")
            & (archived_alloc.execution.dt.year == year),
            ["A", "B", "C"],
        ].to_numpy()
        np.testing.assert_allclose(
            anchor.softmax(-1).expand(len(fold.test[0]), -1).numpy(),
            prior,
            rtol=0,
            atol=1e-10,
        )
        for name, settings in frozen.items():
            variant = Variant(**settings["variant"])
            seed_paths = []
            for seed, epochs in settings["epochs"].items():
                path = root_cache / f"{year}_{name}_{seed}.npz"
                seed_paths.append(
                    evaluate_seed(path, variant, epochs, int(seed), fold, anchor, config, execution)
                )
            paths[name, year] = seed_paths
    schedule = pd.concat(tables, ignore_index=False)
    pd.testing.assert_frame_equal(
        schedule.reset_index(drop=True),
        archive_rows[["decision", "execution", "exit"]],
        check_dtype=False,
    )
    if not np.array_equal(schedule.exit.to_numpy()[:-1], schedule.execution.to_numpy()[1:]):
        raise ValueError("test holding intervals must stitch without gaps or overlap")
    pd.DataFrame(timing).to_csv(root / "walkforward_splits.csv", index=False)
    rows = schedule.index.to_numpy(copy=True)
    q, r = prepared.Q[rows], prepared.R[rows]

    def read_policy(policy: str) -> torch.Tensor:
        rows = archived_alloc.loc[archived_alloc.policy == policy].set_index("execution")
        return torch.tensor(rows.loc[schedule.execution, ["A", "B", "C"]].to_numpy())

    policies = {
        "equal_sleeves": equal_weight(len(schedule)),
        "linear": read_policy("linear_ensemble"),
        "feedforward": read_policy("mlp_ensemble"),
        "static_optimal": read_policy("static_optimal"),
        "archived_transformer": read_policy("transformer_ensemble"),
        "archived_transformer_seeds_0_2": seed_ensemble(
            [read_policy(f"transformer_seed_{seed}") for seed in config.calibration.calib_seeds]
        ),
    }
    for name, label in (("transformer", "regularised_transformer"), ("lstm", "lstm_exploratory")):
        combined, averages = [], []
        for year in years:
            members, means = [], []
            for path in paths[name, year]:
                with np.load(path, allow_pickle=False) as artifact:
                    members.append(torch.from_numpy(artifact["allocations"]))
                    means.append(torch.from_numpy(artifact["average"]))
            averaged = seed_ensemble(members)
            combined.append(averaged)
            averages.append(seed_ensemble(means).expand_as(averaged))
        policies[label] = torch.cat(combined)
        if name == "transformer":
            policies["transformer_train_average"] = torch.cat(averages)

    positions = {label: combine(value, q) for label, value in policies.items()}
    positions["passive_spy"] = passive_weights(len(schedule), "spy")
    positions["passive_60_40"] = passive_weights(len(schedule), "60_40")
    exposure_archive = pd.read_csv("results/final/exposures.csv")
    risk_matched = exposure_archive.loc[exposure_archive.policy == "risk_matched", "SPY"]
    if risk_matched.empty or not np.allclose(
        risk_matched, risk_matched.iloc[0], atol=1e-12, rtol=0
    ):
        raise ValueError("archived risk-matched exposure must be constant")
    positions["passive_risk_matched"] = passive_weights(
        len(schedule), "risk_matched", float(risk_matched.iloc[0])
    )
    rf = risk_free(
        {name: schedule[name].to_numpy() for name in ("decision", "execution", "exit")}, config
    )
    np.testing.assert_allclose(rf, archive_rows.risk_free, atol=1e-12, rtol=0)
    days = float((schedule.exit.iloc[-1] - schedule.execution.iloc[0]).days)
    scores = []
    returns = schedule.reset_index(drop=True).assign(risk_free=rf)
    allocations = []
    for label, position in positions.items():
        result = simulate(position, r, config.costs.kappa_bps_primary / 10000)
        net = result.net_returns.numpy()
        returns[label] = net
        scores.append(
            {
                "policy": label,
                **path_metrics(
                    net,
                    rf,
                    result.turnover.numpy(),
                    result.costs.numpy(),
                    annualization=config.evaluation.annualization,
                    lambda_=config.training.lambda_,
                    calendar_days=days,
                ),
                "annual_gross_mean": float(result.gross_returns.mean())
                * config.evaluation.annualization,
                "annual_net_mean": float(result.net_returns.mean())
                * config.evaluation.annualization,
                "annual_trading_drag": float((result.gross_returns - result.net_returns).mean())
                * config.evaluation.annualization,
                "mean_spy": float(position[:, 0].mean()),
                "mean_passive_sleeve": (
                    float(policies[label][:, 2].mean()) if label in policies else np.nan
                ),
                "within_year_passive_sleeve_sd": (
                    float(
                        pd.Series(policies[label][:, 2].numpy())
                        .groupby(returns.execution.dt.year)
                        .std()
                        .mean()
                    )
                    if label in policies
                    else np.nan
                ),
            }
        )
        allocations.append(
            returns[["execution"]]
            .assign(policy=label, spy=position[:, 0].numpy())
            .join(
                pd.DataFrame(policies[label].numpy(), columns=["A", "B", "C"])
                if label in policies
                else pd.DataFrame(index=returns.index)
            )
        )
    for label, archived in {
        "equal_sleeves": "ew",
        "static_optimal": "static_optimal",
        "linear": "linear_ensemble",
        "feedforward": "mlp_ensemble",
        "archived_transformer": "transformer_ensemble",
        "passive_spy": "spy",
        "passive_60_40": "60_40",
        "passive_risk_matched": "risk_matched",
    }.items():
        np.testing.assert_allclose(returns[label], archive_rows[archived], rtol=0, atol=1e-12)
    metrics = pd.DataFrame(scores).set_index("policy")
    compare = []
    model = "regularised_transformer"
    bootstrap = config.evaluation.bootstrap
    draws = stationary_indices(len(schedule), bootstrap.draws, bootstrap.mean_block, bootstrap.seed)
    model_scores = bootstrap_scores(returns[model].to_numpy(), rf, draws, config)
    for label in positions:
        if label == model:
            continue
        benchmark_scores = bootstrap_scores(returns[label].to_numpy(), rf, draws, config)
        interval = np.quantile(model_scores - benchmark_scores, BOOTSTRAP_CI_QUANTILES, axis=0)
        compare.append(
            {
                "benchmark": label,
                "delta_sharpe": metrics.loc[model, "sharpe"] - metrics.loc[label, "sharpe"],
                "sharpe_low": interval[0, 0],
                "sharpe_high": interval[1, 0],
                "delta_ceq": metrics.loc[model, "ceq"] - metrics.loc[label, "ceq"],
                "ceq_low": interval[0, 1],
                "ceq_high": interval[1, 1],
            }
        )
    metrics.to_csv(root / "test_metrics.csv")
    returns.to_csv(root / "test_weekly_returns.csv", index=False)
    pd.concat(allocations).to_csv(root / "test_allocations.csv", index=False)
    pd.DataFrame(compare).to_csv(root / "test_paired_comparisons.csv", index=False)
    write_json(
        root / "test_manifest.json",
        {
            "selection_sha256": locked_hash,
            **design,
            "python": platform.python_version(),
            "cpu": platform.machine(),
            "periods": len(schedule),
            "calibration_end": config.calibration.dev_end.isoformat(),
            "date_first_test_decision": schedule.decision.iloc[0].date().isoformat(),
            "date_last_test_exit": schedule.exit.iloc[-1].date().isoformat(),
        },
    )
    print(metrics[["sharpe", "ceq", "mean_spy", "mean_passive_sleeve"]], flush=True)
