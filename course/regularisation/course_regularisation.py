"""Reproduce the exploratory course follow-up. Run development before evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from course_monitor import Execution, fit_monitored, patience_choice

from aatc.config import ModelName, Protocol, load_protocol
from aatc.data.snapshot import load_snapshot
from aatc.evaluation.calibration import CalibrationInputs, prepare_calibration
from aatc.training.trainer import Checkpoint, seed_everything

PATIENCE = 50


@dataclass(frozen=True)
class Variant:
    name: str
    model: ModelName
    lr: float
    decay: float
    small: bool = False
    dropout: float = 0.1


def candidates(config: Protocol) -> tuple[Variant, ...]:
    original = config.training.optimizers.transformer
    assert original is not None
    lr, decay = original.lr, original.weight_decay
    return (
        Variant("original", "transformer", lr, decay),
        Variant("smaller", "transformer", lr, decay, small=True),
        Variant("smaller_no_decay", "transformer", lr, 0, small=True),
        Variant("smaller_no_dropout", "transformer", lr, decay, small=True, dropout=0),
        Variant("lstm", "lstm", config.training.lr, config.training.weight_decay),
    )


def variant_config(config: Protocol, variant: Variant) -> Protocol:
    spec = config.models.transformer
    transformer = spec.model_copy(
        update={
            "d_model": spec.d_model // 2 if variant.small else spec.d_model,
            "ff": spec.ff // 2 if variant.small else spec.ff,
            "dropout": variant.dropout,
        }
    )
    return config.model_copy(
        update={"models": config.models.model_copy(update={"transformer": transformer})}
    )


def write_json(path: Path, value: object) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def dev_job(
    output: Path,
    config: Protocol,
    variant: Variant,
    seed: int,
    inputs: CalibrationInputs,
    execution: Execution,
    max_epochs: int,
) -> Path:
    path = output / f"{variant.name}_{seed}.json"
    if path.exists():
        path.with_suffix(".pt").unlink(missing_ok=True)
        return path
    assert config.training.lambda_ is not None
    checkpoint_path = path.with_suffix(".pt")
    model, monitor = fit_monitored(
        variant.model,
        inputs.b_star,
        inputs.train,
        inputs.validation,
        variant_config(config, variant),
        lambda_=config.training.lambda_,
        epochs=max_epochs,
        seed=seed,
        lr=variant.lr,
        weight_decay=variant.decay,
        patience=PATIENCE,
        execution=execution,
        resume_path=checkpoint_path,
    )
    write_json(
        path,
        {
            "variant": asdict(variant),
            "parameters": sum(p.numel() for p in model.parameters()),
            "seed": seed,
            "history": [asdict(point) for point in monitor.history],
        },
    )
    checkpoint_path.unlink(missing_ok=True)
    print(
        f"Finished {variant.name}, seed {seed} at epoch {monitor.history[-1].epochs}",
        flush=True,
    )
    return path


def development(root: Path, execution: Execution, max_epochs: int) -> None:
    if (root / "selection.json").exists():
        print(f"Reusing completed development selection in {root}.")
        return
    config = load_protocol()
    assert config.training.lambda_ is not None
    seed_everything(0)
    inputs = prepare_calibration(load_snapshot(), config, config.training.lambda_)
    archive = Path("results/calibration/epochs.json").read_bytes()
    archived_split = json.loads(archive)["split"]
    calendar_fields = (
        "dev_end",
        "normalizer_train_end",
        "train_decisions",
        "train_last_exit",
        "validation_decisions",
        "validation_last_exit",
    )
    for field in calendar_fields:
        if inputs.metadata[field] != archived_split[field]:
            raise ValueError(f"Archived calibration changed: {field}")
    for field in ("normalizer_mean", "normalizer_std", "static_logits"):
        np.testing.assert_allclose(
            inputs.metadata[field], archived_split[field], rtol=0, atol=1e-12, err_msg=field
        )
    from course_resources import design_fingerprint

    design = {
        **design_fingerprint(config),
        "threads": execution.threads,
        "chunk_size": execution.chunk_size,
        "epochs": max_epochs,
        "patience": PATIENCE,
    }
    key = sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()[:16]
    curves = root / "curves" / key
    curves.mkdir(parents=True, exist_ok=True)
    seeds = config.calibration.calib_seeds
    variants = candidates(config)
    paths = [
        dev_job(curves, config, variant, seed, inputs, execution, max_epochs)
        for variant in variants
        for seed in seeds
    ]
    records, summaries = [], []
    for path in paths:
        result = json.loads(path.read_text())
        history = tuple(Checkpoint(**point) for point in result["history"])
        label, seed = result["variant"]["name"], result["seed"]
        best, stopped = patience_choice(history, PATIENCE)
        minimum = min(history, key=lambda point: point.val_loss)
        first_divergence = next(
            (
                point.epochs
                for point in history[best.epochs + 1 : stopped + 1]
                if point.train_loss < best.train_loss and point.val_loss > best.val_loss
            ),
            None,
        )
        summaries.append(
            {
                "variant": label,
                "seed": seed,
                "parameters": result["parameters"],
                "restored_epoch": best.epochs,
                "stopped_epoch": stopped,
                "restored_train_loss": best.train_loss,
                "restored_val_loss": best.val_loss,
                "full_min_epoch": minimum.epochs,
                "full_min_val_loss": minimum.val_loss,
                "first_divergence_after_restore": first_divergence,
                "final_train_loss": history[-1].train_loss,
                "final_val_loss": history[-1].val_loss,
            }
        )
        records.extend(dict(variant=label, seed=seed, **point) for point in result["history"])
    details = pd.DataFrame(summaries)
    details.to_csv(root / "dev_summary.csv", index=False)
    per_epoch = pd.DataFrame(records)
    per_epoch.to_csv(root / "epoch_losses.csv", index=False)
    plot_curves(per_epoch, details, root / "epoch_losses.png")
    scores = details.groupby("variant")["restored_val_loss"].mean()
    winner = min(("smaller", "original"), key=lambda label: scores[label])
    selected = next(variant for variant in variants if variant.name == winner)
    frozen = {}
    for variant in (selected, variants[-1]):
        rows = details.loc[details.variant == variant.name]
        seed_epochs = {str(row.seed): int(row.restored_epoch) for row in rows.itertuples()}
        frozen[variant.model] = {"variant": asdict(variant), "epochs": seed_epochs}
    write_json(
        root / "selection.json",
        {
            "patience": PATIENCE,
            "training_design": design,
            "archive_calibration_sha256": sha256(archive).hexdigest(),
            "dev_split": inputs.metadata,
            "mean_validation_losses": scores.to_dict(),
            "frozen": frozen,
        },
    )
    print(f"Frozen {winner}: {frozen}", flush=True)


def plot_curves(data: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")

    groups = list(data.groupby("variant", sort=False))
    figure, axes = plt.subplots(len(groups), 2, figsize=(11, 2.3 * len(groups)), sharex=True)
    for row, (label, group) in enumerate(groups):
        for column, loss in enumerate(("train_loss", "val_loss")):
            axis = axes[row, column]
            for seed, seed_rows in group.groupby("seed"):
                line = axis.plot(seed_rows.epochs, 10000 * seed_rows[loss], label=f"Seed {seed}")[0]
                point = summary.loc[(summary.variant == label) & (summary.seed == seed)].iloc[0]
                axis.axvline(
                    point.restored_epoch, color=line.get_color(), alpha=0.35, linestyle=":"
                )
            axis.set_ylabel("Weekly loss (bp)")
            axis.set_title(f"{label.replace('_', ' ')} · {loss.replace('_', ' ')}")
            axis.grid(alpha=0.2)
    axes[0, 0].legend()
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    from course_resources import preflight

    from aatc.walkforward import t10_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", nargs="?", default="smoke", choices=("smoke", "estimate", "dev", "test", "lstm")
    )
    parser.add_argument("--output", type=Path, default=Path("course/regularisation/results"))
    parser.add_argument("--threads", type=int, choices=(2, 3, 4), default=2)
    parser.add_argument("--jobs", type=int, choices=(1,), default=1, help=argparse.SUPPRESS)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--save-every", type=int, default=10)
    args = parser.parse_args()
    if min(args.chunk_size, args.max_epochs, args.save_every) < 1:
        parser.error("chunk size, epoch cap and save interval must be positive")
    execution = Execution(args.threads, args.chunk_size, args.save_every)
    with t10_lock(Path("results/cache/course_regularisation/session.lock")):
        if args.stage in ("smoke", "estimate"):
            preflight(args.output, execution, args.max_epochs, estimate=args.stage == "estimate")
        elif args.stage == "dev":
            if not (args.output / "selection.json").exists():
                preflight(args.output, execution, args.max_epochs, estimate=True)
            development(args.output, execution, args.max_epochs)
        elif args.stage == "test":
            from course_evaluation import evaluation

            evaluation(args.output, execution)
        else:
            from course_lstm import lstm_diagnostics

            lstm_diagnostics(args.output, execution.threads)


if __name__ == "__main__":
    main()
