"""A1 metadata/resource feasibility only; no observations, fitted state or OOS metrics loaded."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import psutil
import yaml

from aatc.config import load_protocol
from aatc.execution import GIB, MIB, choose_workers, estimated_worker_peak
from aatc.study2.seal import digest

ROOT = Path(__file__).resolve().parents[1]


def makespan(durations: list[float], workers: int) -> float:
    if workers < 1 or any(d < 0 for d in durations):
        raise ValueError("positive worker count and nonnegative durations required")
    slots = [0.0] * workers
    for duration in durations:
        slot = min(range(workers), key=lambda i: slots[i])
        slots[slot] += duration
    return max(slots)


def parameter_counts(features: int, outputs: int) -> dict[str, int]:
    config = load_protocol()
    hidden = config.models.mlp.hidden
    d, ff = config.models.transformer.d_model, config.models.transformer.ff
    encoder = 4 * d * d + 9 * d + 2 * d * ff + ff
    return {
        "linear": (features + 1) * outputs,
        "mlp": (features + 1) * hidden + (hidden + 1) * outputs,
        "transformer": (features + 1) * d
        + config.features.lookback_days * d
        + config.models.transformer.n_layers * encoder
        + (d + 1) * d
        + (d + 1) * outputs,
        "linear_flat": (features * config.features.lookback_days + 1) * outputs,
    }


def main() -> None:
    draft = yaml.safe_load((ROOT / "configs/study2/protocol.yaml").read_text("utf-8"))
    spec = draft["runtime"]
    config = load_protocol()
    # These three inputs contain the expressly authorized operational timing/resource evidence.
    probe = json.loads((ROOT / "results/runtime_probe.json").read_text("utf-8"))
    saved = json.loads((ROOT / "results/runtime_estimate.json").read_text("utf-8"))
    t10 = json.loads((ROOT / "results/t10_manifest_summary.json").read_text("utf-8"))
    first = probe["first_fold"]
    records = first["seed_timings"]
    names = spec["models"]
    means = {
        name: sum(r["seconds"] for r in records if r["model"] == name)
        / sum(r["model"] == name for r in records)
        for name in names
    }
    original = makespan([means[r["model"]] for r in records], first["execution"]["workers"])
    overhead = max(0.0, first["wall_seconds"] - original)
    observed_peak = max(r["peak_bytes"] for r in records)
    baseline = spec["process_base_mib"] * MIB
    historical = {}
    for session in t10["sessions"]:
        for year, plan in session["fold_plans"].items():
            historical[int(year)] = plan["available_bytes"]
    ram = psutil.virtual_memory()
    scenarios = {
        f"constant_{g}GiB": {f["year"]: int(g * GIB) for f in saved["folds"]}
        for g in spec["sensitivity_free_ram_gib"]
    }
    scenarios["historical_T10_RAM"] = historical
    scenarios["current_RAM_constant"] = {f["year"]: int(ram.available) for f in saved["folds"]}
    base_counts = parameter_counts(spec["baseline_features"], spec["baseline_sleeves"])
    rows, fold_rows = [], []
    for variant, dimensions in draft["variants"].items():
        f, k = dimensions["features"], len(dimensions["sleeves"])
        counts = parameter_counts(f, k)
        multipliers = {
            name: max(
                f / spec["baseline_features"],
                k / spec["baseline_sleeves"],
                counts[name] / base_counts[name],
            )
            for name in names
        }
        memory_factor = max(multipliers.values())
        for epoch_name, epochs in spec["epoch_scenarios"].items():
            epochs_by_model = dict(zip(names, epochs, strict=True))
            old_epochs = dict(zip(names, spec["epoch_scenarios"]["study1_selected"], strict=True))
            for scenario, availability in scenarios.items():
                total, minimum_workers, maximum_workers = 0.0, 11, 0
                impossible = False
                for fold in saved["folds"]:
                    year, training_rows = fold["year"], fold["train_rows"]
                    scale = training_rows / first["train_rows"]
                    old_peak = max(
                        estimated_worker_peak(training_rows),
                        int(baseline + (observed_peak - baseline) * scale),
                    )
                    peak = int(baseline + (old_peak - baseline) * memory_factor)
                    try:
                        plan = choose_workers(
                            peak,
                            available_bytes=availability[year],
                            total_bytes=int(ram.total),
                            max_workers=config.calibration.n_jobs,
                        )
                    except MemoryError:
                        impossible = True
                        break
                    jobs = [
                        means[name]
                        * scale
                        * multipliers[name]
                        * epochs_by_model[name]
                        / old_epochs[name]
                        for name in names
                        for _ in config.training.seeds
                    ]
                    seconds = spec["parameter_margin"] * (
                        makespan(jobs, plan.workers)
                        + overhead * max(1.0, scale)
                        + saved["setup_seconds_per_command"]
                        + (spec["har_setup_seconds_per_fold_allowance"] if variant == "A1b" else 0)
                    )
                    total += seconds
                    minimum_workers = min(minimum_workers, plan.workers)
                    maximum_workers = max(maximum_workers, plan.workers)
                    fold_rows.append(
                        dict(
                            variant=variant,
                            epoch_scenario=epoch_name,
                            ram_scenario=scenario,
                            year=year,
                            train_rows=training_rows,
                            seconds=seconds,
                            execution=asdict(plan),
                        )
                    )
                rows.append(
                    dict(
                        variant=variant,
                        epoch_scenario=epoch_name,
                        ram_scenario=scenario,
                        hours=None if impossible else total / 3600,
                        insufficient_memory=impossible,
                        workers_min=minimum_workers,
                        workers_max=maximum_workers,
                        exceeds_10h=None if impossible else total > spec["decision_hours"] * 3600,
                        parameter_counts=counts,
                        work_multipliers=multipliers,
                        memory_multiplier=memory_factor,
                    )
                )
    manifests = [
        ROOT / "data/snapshot/manifest.json",
        ROOT / "data/study2/risk/manifest.json",
        ROOT / "data/study2/sealed/manifest.json",
    ]
    data = []
    for path in manifests:
        manifest = json.loads(path.read_text("utf-8"))
        for filename, record in manifest["files"].items():
            assert digest(path.parent / filename) == record["sha256"]
            data.append(dict(path=(path.parent / filename).relative_to(ROOT).as_posix(), **record))
    output = dict(
        study="A1",
        status="draft feasibility, no training or test-period performance",
        generated_at_utc=datetime.now(UTC).isoformat(),
        available_ram_bytes=int(ram.available),
        total_ram_bytes=int(ram.total),
        baseline_parameters=base_counts,
        mean_seed_seconds=means,
        nonworker_overhead_reference_seconds=overhead,
        t09_original_estimate_hours=saved["estimated_hours"],
        t10_observed_session_lower_bound_hours=t10["interruption_investigation"][
            "session_time_lower_bound_hours"
        ],
        t10_completed_fold_seconds=t10["completion"]["fold_fit_seconds"],
        t10_actual_workers=t10["completion"]["workers_by_fold"],
        data_metadata=data,
        estimates=rows,
        folds=fold_rows,
        input_sha256={
            name: digest(ROOT / name)
            for name in (
                "results/runtime_probe.json",
                "results/runtime_estimate.json",
                "results/t10_manifest_summary.json",
                "configs/study2/protocol.yaml",
            )
        },
    )
    target = ROOT / "docs/study2/feasibility.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    text = [
        "# A1 stage 1 feasibility\n\n"
        "Draft only; no training or test-period performance statistics.\n",
        "## Data metadata only\n\n| Ticker | Rows | First | Last | SHA256 |\n"
        "|---|---:|---|---|---|",
    ]
    text += [
        f"| {r['ticker']} | {r['rows']} | {r['first_date']} | {r['last_date']} | `{r['sha256']}` |"
        for r in data
    ]
    text.append(
        "\nExisting four-ETF/IRX snapshot supplies the original inputs and SHY cash asset. "
        "VIX is new. EFA/EEM remain sealed: only acquisition metadata and opaque hashes "
        "were checked. Exact confirmation calendars/corporate actions await unseal. "
        "No prices, returns, volatilities or test-period outcomes were summarized.\n"
    )
    text.append(
        "## Runtime method and uncertainty\n\n"
        "Read only committed T09/T10 operational metadata, "
        "never raw runs or final research tables. "
        "Average all ten T09 seed durations within each model; scale linearly with saved training "
        "rows and epoch scenario. Multiply work by "
        "max(input ratio, output ratio, parameter ratio). "
        "Schedule the registered model/seed order greedily on RAM-feasible worker slots. Scale "
        "measured worker memory above its fixed process base by the maximum dimensional factor; "
        "retain the existing larger profile estimate, 25% RAM headroom, 1 GiB reserve and ceiling "
        "eleven. Add measured nonworker overhead, saved setup, "
        "a one-minute unmeasured HAR/preparation "
        "allowance per A1b fold, then the inherited 25% time margin. The allowance and dimensional "
        "scaling are planning assumptions, not measured bounds; sequence activation memory and "
        "changed optimization trajectories may differ. No new timing fit/probe was run.\n\n"
        f"T09 reference estimate {saved['estimated_hours']:.2f} h was RAM constrained. "
        f"T10 evidenced sessions >={output['t10_observed_session_lower_bound_hours']:.6f} h "
        "are a lower bound with deliberate shutdowns, not a complete future runtime measurement. "
        "Historical-T10-RAM estimates reuse its final per-fold RAM observations, recomputing safe "
        "worker counts for the larger design. Constant-RAM cases assume that RAM remains free "
        "throughout; current-RAM is a transient desktop observation.\n"
    )
    text.append(
        "| Variant | Epoch assumption | RAM scenario | Hours | Workers min/max |\n"
        "|---|---|---|---:|---|"
    )
    for row in rows:
        hours = "cannot fit" if row["hours"] is None else f"{row['hours']:.2f}"
        text.append(
            f"| {row['variant']} | {row['epoch_scenario']} | {row['ram_scenario']} | {hours} | "
            f"{row['workers_min']}/{row['workers_max']} |"
        )
    text.append(
        "\nThe Study 1 epoch scenario is an estimating assumption, not selected A1 settings. "
        "The all-upper-grid case retains the full allowed checkpoints; actual settings require "
        "separate dev-only calibration. Figures cover one base walk-forward per variant, not "
        "calibration, controls, weekday fits or the two confirmation runs. Confirmation adds two "
        "A1b-sized runs and their own preprocessing, with the same frozen settings.\n\n"
        "## Options for human review — none chosen\n\n"
        "- Preserve the design and use human-launched multi-night sessions "
        "with the T10 supervisor, sleep inhibition, OS process-tree cleanup, "
        "atomic completion/resume and separate A1 namespaces.\n"
        "- Free RAM/close other applications and let the inherited RAM rule "
        "choose safe CPU workers; "
        "one thread each, never GPU/float32. Consider a compatible higher-RAM CPU host only with "
        "determinism verification, not unmeasured promised speedups.\n"
        "- Fewer Linear/MLP epochs require an explicit pre-freeze design amendment; do not choose "
        "them from this estimate or silently override calibration. "
        "Transformer cost may dominate.\n\n"
        "The ~10-hour flag is a planning trigger; the inherited eight-hour execution stop still "
        "requires human resolution for A1. Stage 1 stops for review regardless.\n"
    )
    (ROOT / "docs/study2/FEASIBILITY.md").write_text(
        "\n".join(text).rstrip() + "\n", encoding="utf-8", newline="\n"
    )
    print(
        "Metadata and dimensional runtime scenarios saved; "
        "no model fitting or OOS metric computation."
    )


if __name__ == "__main__":
    main()
