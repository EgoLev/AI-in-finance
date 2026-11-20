"""Export every registered dev candidate and the mean-loss selections without retraining."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def main() -> None:
    root = Path("results/calibration")
    report = json.loads((root / "epochs.json").read_text(encoding="utf-8"))
    table = root / "grid.csv"
    selected = root / "selected.md"
    if table.exists() or selected.exists():
        raise FileExistsError("calibration exports already exist")
    fields = [
        "model",
        "lr",
        "weight_decay",
        "epochs",
        "mean_train_loss",
        "mean_val_loss",
        "val_loss_seed_0",
        "val_loss_seed_1",
        "val_loss_seed_2",
    ]
    with table.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in report["grid"]:
            writer.writerow(
                {
                    **{key: row[key] for key in fields[:6]},
                    **{
                        f"val_loss_seed_{i}": value
                        for i, value in enumerate(row["seed_val_losses"])
                    },
                }
            )
    lines = [
        "# Registered dev calibration",
        "",
        "Selected by mean fixed-window validation loss over seeds 0-2; no Sharpe selection.",
        "All 72 candidate rows and seed losses are preserved in grid.csv and epochs.json.",
        "",
        "| Model | lr | Weight decay | Epochs | Mean validation loss |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, choice in report["selected"].items():
        lines.append(
            f"| {name} | {choice['lr']:.12g} | {choice['weight_decay']:.12g} | "
            f"{choice['epochs']} | {choice['mean_val_loss']:.17g} |"
        )
    lines += [
        "",
        "Excluded before calibration: " + ", ".join(report["excluded"]) + ".",
        "",
        "T07's post-calibration controls must run once before T08; a failed model is excluded",
        "under the predeclared gate without trying a runner-up.",
    ]
    with selected.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"Exported {len(report['grid'])} candidate rows and {len(report['selected'])} selections")


if __name__ == "__main__":
    main()
