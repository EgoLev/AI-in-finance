"""Read-only evaluation of immutable walk-forward paths, with fail-closed research gates."""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from aatc import ASSETS, SLEEVES
from aatc.config import (
    IRX_DAYS_PER_YEAR,
    SUSPICIOUS_DELTA_SHARPE,
    SUSPICIOUS_PLACEBO_PERCENTILE,
    Protocol,
)
from aatc.data.snapshot import load_snapshot
from aatc.data.verify import align_irx
from aatc.evaluation.inference import bootstrap_pair, placebo_null
from aatc.evaluation.metrics import Array, paired_estimands, path_metrics
from aatc.models.allocation import simplex_vertex_mask
from aatc.walkforward import check_protocol, market_hash, read_npz, verify_fold, verify_hashes

LOGGER = logging.getLogger(__name__)


class SuspiciousResultError(RuntimeError):
    """Hard stop 4: preserve evidence and do not continue the research pipeline."""


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def markdown_table(table: pd.DataFrame) -> str:
    """Render committed tables without a separate formatting dependency."""
    rows = [
        "| " + " | ".join(map(str, table.columns)) + " |",
        "| " + " | ".join("---" for _ in table.columns) + " |",
    ]
    rows += [
        "| " + " | ".join(str(x) for x in row) + " |"
        for row in table.itertuples(index=False, name=None)
    ]
    return "\n".join(rows) + "\n"


def risk_free(data: dict[str, Any], config: Protocol) -> Array:
    """Use only the IRX close known on each decision, compounded over actual e-to-exit days."""
    market = load_snapshot(config.data.snapshot_dir)
    irx = align_irx(market, config).reindex(pd.DatetimeIndex(data["decision"])).to_numpy()
    days = (data["exit"] - data["execution"]) / np.timedelta64(1, "D")
    return np.asarray((1 + irx / 100) ** (days / IRX_DAYS_PER_YEAR) - 1, dtype=np.float64)


def load_run(folder: Path) -> tuple[Protocol, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Require frozen matching provenance and complete hash-verified folds before OOS reading."""
    config, protocol_hash = check_protocol(Path("configs/protocol.yaml"))
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    completion = json.loads((folder / "completion.json").read_text("utf-8"))
    verify_hashes(folder, completion["artifact_hashes"])
    if (
        manifest["protocol_hash"] != protocol_hash
        or manifest["config"] != config.model_dump(mode="json", by_alias=True)
        or manifest["synthetic"]
        or manifest["dirty"]
    ):
        raise ValueError("evaluation requires the complete frozen real-data run")
    market = load_snapshot(config.data.snapshot_dir)
    if manifest["data_hash"] != market_hash(market):
        raise ValueError("run snapshot differs from current verified snapshot")
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    if completion["years"] != years:
        raise ValueError("missing evaluation folds")
    for year in years:
        verify_fold(folder / f"folds/{year}")
    return config, manifest, completion, read_npz(folder / "stitched/data.npz")


def check_deltas(deltas: dict[str, float]) -> None:
    """Apply hard stop 4 to every registered OOS policy, including individual seeds."""
    suspicious = {k: v for k, v in deltas.items() if v > SUSPICIOUS_DELTA_SHARPE}
    if suspicious:
        raise SuspiciousResultError(f"OOS delta Sharpe > {SUSPICIOUS_DELTA_SHARPE}: {suspicious}")


def check_percentiles(percentiles: Array) -> None:
    """Apply hard stop 4 to either primary placebo percentile, without rounding."""
    if (percentiles > SUSPICIOUS_PLACEBO_PERCENTILE).any():
        raise SuspiciousResultError(f"primary placebo percentile > 99%: {percentiles.tolist()}")


def write_primary(run_id: str, output: Path = Path("results/final")) -> dict[str, Any]:
    """Evaluate saved 2013-cutoff predictions once; never fit or alter the source run."""
    torch.set_num_threads(1)
    folder = Path("results/runs") / run_id
    config, manifest, completion, data = load_run(folder)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "primary.json").exists() or (output / "BLOCKED.json").exists():
        raise FileExistsError("primary evaluation already archived; do not overwrite")
    rf = risk_free(data, config)
    positions = read_npz(folder / "stitched/positions.npz")
    allocations = {}
    years = completion["years"]
    folds = [read_npz(folder / f"folds/{y}/allocations.npz") for y in years]
    for name in folds[0]:
        allocations[name] = np.concatenate([f[name] for f in folds])
    days = float((data["exit"][-1] - data["execution"][0]) / np.timedelta64(1, "D"))
    if config.training.lambda_ is None:
        raise ValueError("lambda not frozen")
    rows, paths = [], {}
    for name, weights in positions.items():
        saved = read_npz(folder / f"stitched/returns/{name}.npz")
        paths[name] = saved["net_returns"]
        stats = path_metrics(
            paths[name],
            rf,
            saved["turnover"],
            saved["costs"],
            annualization=config.evaluation.annualization,
            lambda_=config.training.lambda_,
            calendar_days=days,
        )
        alloc = allocations.get(name)
        stats.update(
            {f"exposure_{asset}": float(weights[:, i].mean()) for i, asset in enumerate(ASSETS)}
        )
        stats.update(
            {
                f"allocation_std_{sleeve}": float(alloc[:, i].std(ddof=1))
                if alloc is not None
                else np.nan
                for i, sleeve in enumerate(SLEEVES)
            }
        )
        stats["vertex_share"] = (
            float(simplex_vertex_mask(torch.tensor(alloc)).double().mean())
            if alloc is not None
            else np.nan
        )
        rows.append({"policy": name, "status": "available", "exclusion_reason": "", **stats})
    table = pd.DataFrame(rows)
    benchmark = float(table.loc[table.policy == "static_optimal", "sharpe"].iloc[0])
    table["delta_sharpe_vs_static"] = table.sharpe - benchmark
    for excluded_model in config.models.excluded:
        reason = {
            "mlp_flat": "failed overfit control",
            "lstm": "failed overfit and sequence controls",
        }[excluded_model]
        table.loc[len(table)] = {
            "policy": excluded_model,
            "status": "excluded",
            "exclusion_reason": reason,
        }
    table.to_csv(output / "ladder.csv", index=False, lineterminator="\n")
    (output / "ladder.md").write_text(markdown_table(table), encoding="utf-8", newline="\n")
    try:
        check_deltas(dict(zip(table.policy, table.delta_sharpe_vs_static, strict=True)))
        anchors = [
            np.asarray(
                json.loads((folder / f"folds/{y}/anchor.json").read_text("utf-8"))["allocation"],
                dtype=np.float64,
            )
            for y in years
        ]
        sleeves = [read_npz(folder / f"folds/{y}/test.npz")["Q"] for y in years]
        null = placebo_null(anchors, sleeves, data["R"], rf, config)
        base = paired_estimands(
            paths["static_optimal"], rf, config.evaluation.annualization, config.training.lambda_
        )
        observed = (
            paired_estimands(
                paths["transformer_ensemble"],
                rf,
                config.evaluation.annualization,
                config.training.lambda_,
            )
            - base
        )
        delta_null = null - base
        percentiles = (delta_null <= observed).mean(axis=0) * 100
        pd.DataFrame(delta_null, columns=["delta_sharpe", "delta_ceq"]).to_csv(
            output / "placebo.csv", index=False, lineterminator="\n"
        )
        write_json(
            output / "primary_point_estimates.json",
            {
                "delta_sharpe": float(observed[0]),
                "delta_ceq": float(observed[1]),
                "placebo_percentiles": percentiles.tolist(),
            },
        )
        check_percentiles(percentiles)
    except SuspiciousResultError as error:
        write_json(
            output / "BLOCKED.json", {"hard_stop": 4, "run_id": run_id, "reason": str(error)}
        )
        raise
    pairs = [
        ("transformer_ensemble", "static_optimal"),
        ("static_optimal", "ew"),
        ("linear_ensemble", "static_optimal"),
        ("mlp_ensemble", "linear_ensemble"),
        ("transformer_ensemble", "mlp_ensemble"),
        ("linear_flat_ensemble", "linear_ensemble"),
    ]
    ci_rows = []
    for model, bench in pairs:
        for block in (
            config.evaluation.bootstrap.mean_block,
            *config.evaluation.bootstrap.block_sensitivity,
        ):
            ci, _ = bootstrap_pair(paths[model], paths[bench], rf, config, block)
            point = paired_estimands(
                paths[model], rf, config.evaluation.annualization, config.training.lambda_
            ) - paired_estimands(
                paths[bench], rf, config.evaluation.annualization, config.training.lambda_
            )
            for i, metric in enumerate(("delta_sharpe", "delta_ceq")):
                ci_rows.append(
                    {
                        "model": model,
                        "benchmark": bench,
                        "block": block,
                        "metric": metric,
                        "estimate": float(point[i]),
                        "lower": float(ci[0, i]),
                        "upper": float(ci[1, i]),
                    }
                )
    cis = pd.DataFrame(ci_rows)
    cis.to_csv(output / "confidence_intervals.csv", index=False, lineterminator="\n")
    (output / "confidence_intervals.md").write_text(
        markdown_table(cis), encoding="utf-8", newline="\n"
    )
    primary = {
        "run_id": run_id,
        "periods": len(rf),
        "execution_start": str(data["execution"][0]),
        "last_exit": str(data["exit"][-1]),
        "delta_sharpe": float(observed[0]),
        "delta_ceq": float(observed[1]),
        "placebo_percentiles": percentiles.tolist(),
        "primary_cis": cis[
            (cis.model == "transformer_ensemble") & (cis.benchmark == "static_optimal")
        ].to_dict("records"),
        "hard_stop_4_passed": True,
        "protocol_hash": manifest["protocol_hash"],
        "data_hash": manifest["data_hash"],
        "training_source_sha": manifest["git_sha"],
        "evaluation_source_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "evaluation_source_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        ),
        "completion_sha256": hashlib.sha256((folder / "completion.json").read_bytes()).hexdigest(),
        "bootstrap": config.evaluation.bootstrap.model_dump(),
        "placebo": config.evaluation.placebo.model_dump(),
        "definitions": "docs/DECISIONS.md D-042",
    }
    write_json(output / "primary.json", primary)
    wealth = pd.DataFrame(
        {name: np.concatenate([[1.0], (1 + r).cumprod()]) for name, r in paths.items()},
        index=pd.DatetimeIndex(np.concatenate([data["execution"][:1], data["exit"]])),
    )
    wealth.index.name = "date"
    wealth.to_csv(output / "wealth.csv", lineterminator="\n")
    pd.DataFrame(
        {
            "decision": data["decision"],
            "execution": data["execution"],
            "exit": data["exit"],
            "risk_free": rf,
            **paths,
        }
    ).to_csv(output / "weekly_returns.csv", index=False, lineterminator="\n")
    fig, ax = plt.subplots(figsize=(11, 5))
    for name in ("ew", "static_optimal", "linear_ensemble", "mlp_ensemble", "transformer_ensemble"):
        ax.plot(wealth.index, wealth[name], label=name)
    ax.set(ylabel="Net wealth (initial = 1)", title="Fixed Friday OOS paths; costs 5 bp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "wealth.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, metric in enumerate(("Delta Sharpe", "Delta CEQ")):
        axes[i].hist(delta_null[:, i], bins=30, label="Registered placebo")
        axes[i].axvline(observed[i], color="red", label="Transformer ensemble")
        axes[i].set_title(metric)
        axes[i].legend()
    fig.tight_layout()
    fig.savefig(output / "placebo.png", dpi=150)
    plt.close(fig)
    LOGGER.info("Primary estimates: %s", primary)
    return primary
