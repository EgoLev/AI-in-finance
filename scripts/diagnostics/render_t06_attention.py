"""Export all measured attention positions and a plot, without performing another fit."""

import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def main() -> None:
    directory = Path(__file__).resolve().parent
    report = json.loads((directory / "t06_sequence.json").read_text(encoding="utf-8"))
    assert report["source_unchanged"]
    positions = report["attention_oos"]["zero_based_positions"]
    train = report["attention_train"]["mean_by_position"]
    oos = report["attention_oos"]["mean_by_position"]
    signal_position = report["information"]["lag_ten_zero_based_row"]
    with (directory / "t06_attention.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["position", "trading_rows_before_decision", "train_mean", "oos_mean"])
        writer.writerows(
            (position, len(positions) - 1 - position, train[position], oos[position])
            for position in positions
        )
    figure = Figure(figsize=(10, 4))
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.plot(positions, train, label="Train mean", alpha=0.65)
    axes.plot(positions, oos, label="Synthetic OOS mean", linestyle="--")
    axes.axvline(
        signal_position, color="tab:red", label=f"Planted signal: position {signal_position}"
    )
    axes.axhline(1 / len(positions), color="gray", linestyle=":", label="Uniform attention")
    axes.set(
        xlabel="Sequence position (59 = decision day)",
        ylabel="Last-token attention weight",
        title="Unchanged Transformer, 1,000 epochs: average across samples and four heads",
    )
    axes.legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / "t06_attention.png", dpi=150)


if __name__ == "__main__":
    main()
