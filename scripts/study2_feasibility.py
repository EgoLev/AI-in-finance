"""A1 metadata/resource feasibility only; no observations, fitted state or OOS metrics loaded."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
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


def forecaster_macs(features: int, hidden: int, lookback: int) -> int:
    """Dense forward multiply-add proxy; not a measured recurrent CPU throughput estimate."""
    return lookback * 4 * hidden * (features + hidden) + hidden


def daily_date_counts(path: Path, year: int) -> int:
    """Count first-block vendor dates strictly before year, without parsing return values."""
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as archive:
        member = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        lines = archive.read(member).decode("utf-8-sig").splitlines()
    count, started = 0, False
    for line in lines:
        key = line.split(",", 1)[0].strip()
        if len(key) == 8 and key.isdigit():
            started = True
            count += int(int(key[:4]) < year)
        elif started:
            break
    return count


def forecast_estimates(draft: dict[str, Any], means: dict[str, float]) -> dict[str, Any]:
    """Date/count/dimension estimates only; no learned forecaster or volatility is evaluated."""
    risk, spec = draft["risk"], draft["runtime"]
    lstm = risk["lstm"]
    macs = forecaster_macs(lstm["input_features"], lstm["hidden"], lstm["lookback"])
    # Same 60-step Study 1 Transformer; attention and dense multiply-add counts, not latency.
    config = load_protocol()
    d = config.models.transformer.d_model
    ff = config.models.transformer.ff
    length = config.features.lookback_days
    reference = (
        length * (spec["baseline_features"] * d + 4 * d * d + 2 * d * ff)
        + 2 * length**2 * d
        + d * d
        + d * spec["baseline_sleeves"]
    )
    probe = json.loads((ROOT / "results/runtime_probe.json").read_text("utf-8"))
    baseline_epochs = spec["epoch_scenarios"]["study1_selected"][
        spec["models"].index("transformer")
    ]
    seconds_per_example_epoch = (
        means["transformer"]
        / (probe["first_fold"]["train_rows"] * baseline_epochs)
        * macs
        / reference
    )
    french = ROOT / "data/study2/french"
    meta = json.loads((french / "manifest.json").read_text("utf-8"))
    all_etfs = {}
    for group in ("data/snapshot", "data/study2/primary_global", "data/study2/breadth"):
        document = json.loads((ROOT / group / "manifest.json").read_text("utf-8"))
        all_etfs.update({r["ticker"]: r for r in document["files"].values()})
    plans = []
    for variant, assets in (
        ("A1b", draft["data"]["primary_risky_assets"]),
        ("A1c", draft["data"]["breadth_risky_assets"]),
    ):
        sample_counts = {}
        for year in range(spec["forecast_years"][0], spec["forecast_years"][1] + 1):
            n = sum(
                series
                * max(
                    0,
                    daily_date_counts(french / meta["sources"][name]["archive"], year)
                    - spec["forecaster_prefix_window_overhead"],
                )
                for name, series in (("market", 1), ("industry49", 49))
            )
            # Calendar weekdays overcount holidays/gaps, deliberately an upper sample proxy.
            for asset in assets:
                record = all_etfs[asset]
                end = min(date(year, 1, 1), date.fromisoformat(record["last_date"]))
                start = date.fromisoformat(record["first_date"])
                available = max(0, int(np.busday_count(start, end))) if end > start else 0
                n += max(
                    0, min(record["rows"], available) - spec["forecaster_prefix_window_overhead"]
                )
            sample_counts[year] = n
        for epochs in spec["forecaster_epoch_scenarios"]:
            for kernel in spec["forecaster_kernel_factors"]:
                factor = (
                    seconds_per_example_epoch * epochs * kernel * spec["parameter_margin"] / 3600
                )
                plans.append(
                    dict(
                        variant=variant,
                        epochs=epochs,
                        kernel_factor=kernel,
                        annual_feature_bank_hours=sum(sample_counts.values()) * factor,
                        real_14_fold_forecaster_hours=sum(
                            n for y, n in sample_counts.items() if y >= 2013
                        )
                        * factor,
                        cold_repeated_prefix_hours=sum(
                            sum(n for y, n in sample_counts.items() if y <= test_year)
                            for test_year in range(2013, 2027)
                        )
                        * factor,
                        annual_fits=len(sample_counts),
                        cold_fits=217,
                        sample_count_proxy_by_year=sample_counts,
                    )
                )
    return dict(
        parameter_count=4 * lstm["hidden"] * (lstm["input_features"] + lstm["hidden"] + 2)
        + lstm["hidden"]
        + 1,
        LSTM_forward_MAC_proxy=macs,
        Transformer_forward_MAC_proxy=reference,
        seconds_per_example_epoch_proxy=seconds_per_example_epoch,
        workers=spec["forecaster_workers"],
        estimates=plans,
        limitations="No timing probe; MAC ratio is not latency. Kernel factors are scenarios, "
        "not bounds. Date-only sample proxy overcounts missing windows; "
        "excludes controls/calibration. "
        "Serial CPU fits, streamed batches; no memory claim from materializing all windows.",
    )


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
    designs = {
        **draft["variants"],
        "K_full_per_market": draft["variants"]["A1c"],
        "K_reduced_per_market": draft["variants"]["A1c"],
    }
    for variant, dimensions in designs.items():
        f, k = dimensions["features"], len(dimensions["sleeves"])
        assets = 11 if variant.startswith("K_") else 10 if variant == "A1c" else 4
        run_names = draft["confirmation"]["models"] if variant == "K_reduced_per_market" else names
        run_seeds = (
            draft["confirmation"]["seeds"]
            if variant == "K_reduced_per_market"
            else config.training.seeds
        )
        counts = parameter_counts(f, k)
        multipliers = {
            name: max(
                f / spec["baseline_features"],
                k / spec["baseline_sleeves"],
                counts[name] / base_counts[name],
                assets / 4,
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
                        for name in run_names
                        for _ in run_seeds
                    ]
                    seconds = spec["parameter_margin"] * (
                        makespan(jobs, plan.workers)
                        + overhead * max(1.0, scale)
                        + saved["setup_seconds_per_command"]
                        + (spec["har_setup_seconds_per_fold_allowance"] if variant != "A1a" else 0)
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
        ROOT / "data/study2/primary_global/manifest.json",
        ROOT / "data/study2/breadth/manifest.json",
        ROOT / "data/study2/french/manifest.json",
        ROOT / "data/study2/sealed_k/manifest.json",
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
        forecaster=forecast_estimates(draft, means),
        estimates=rows,
        folds=fold_rows,
        input_sha256={
            name: digest(ROOT / name)
            for name in (
                "results/runtime_probe.json",
                "results/runtime_estimate.json",
                "results/t10_manifest_summary.json",
                "configs/study2/protocol.yaml",
                "data/study2/french/manifest.json",
                "data/study2/primary_global/manifest.json",
                "data/study2/breadth/manifest.json",
                "data/study2/sealed_k/manifest.json",
                "scripts/study2_feasibility.py",
            )
        },
    )
    historical_rows = {
        r["variant"]: r
        for r in rows
        if r["ram_scenario"] == "historical_T10_RAM" and r["epoch_scenario"] == "study1_selected"
    }
    full_k = historical_rows["K_full_per_market"]["hours"] * 3
    reduced_k = historical_rows["K_reduced_per_market"]["hours"] * 3
    if not full_k > spec["decision_hours"]:
        raise ValueError("confirmation reduction not justified by the written runtime rule")
    output["confirmation_runtime_decision"] = dict(
        basis="historical_T10_RAM; Study1 epochs as estimating assumption only",
        full_three_market_controller_hours=full_k,
        selected_three_market_controller_hours=reduced_k,
        selected_models=draft["confirmation"]["models"],
        selected_seeds=draft["confirmation"]["seeds"],
        reason="full three-market controller estimate exceeds ten hours; no outcome used",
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
        "EFA/EEM audited/reclassified with unchanged bytes. K (EWJ/EWU/EWC) stays sealed. "
        "French units/missing codes and first value-weighted daily block were checked. "
        "DBC starts February 2006; no fabricated history. Exact K calendars/actions await unseal. "
        "No prices, returns, volatilities or test-period outcomes were summarized.\n"
    )
    text.append(
        "## Runtime method and uncertainty\n\n"
        "Read only committed T09/T10 operational metadata, "
        "never raw runs or final research tables. "
        "Average all ten T09 seed durations within each model; scale linearly with saved training "
        "rows and epoch scenario. Multiply work by "
        "max(input ratio, output ratio, parameter ratio, portfolio-asset ratio). "
        "Schedule the registered model/seed order greedily on RAM-feasible worker slots. Scale "
        "measured worker memory above its fixed process base by the maximum dimensional factor; "
        "retain the existing larger profile estimate, 25% RAM headroom, 1 GiB reserve and ceiling "
        "eleven. Add measured nonworker overhead, saved setup, "
        "a one-minute unmeasured HAR/preparation "
        "allowance per risk-enabled fold, then the inherited 25% margin. Allowance and dimension "
        "scaling are planning assumptions, not measured bounds; sequence activation memory and "
        "changed optimization trajectories may differ. No new timing fit/probe was run.\n\n"
        "Saved Study1 weekly training-row counts are retained for A1c as a planning proxy; "
        "its later DBC/252-session warmup can shorten early training history. This can overstate "
        "controller work, while unmeasured new preparation costs can understate total time.\n\n"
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
        "calibration, controls, weekday fits or forecaster training. K rows are per market; "
        "multiply by three for all markets. Include eleven assets: all nine A/B assets, "
        "SHY and the new C ticker. No performance enters the reduction decision.\n\n"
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
    text.append(
        "## Pooled forecaster pretraining and causal-feature cost\n\n"
        "No LSTM was trained or timed. Use the saved Transformer time per example-epoch "
        "(442.815992 seconds / 351 / 1000), multiplied by the dense forward MAC ratio "
        "LSTM/Transformer. One-layer H32/input5 LSTM has 5,025 parameters including two "
        "bias vectors and scalar head. MACs count four recurrent gates for 60 steps versus "
        "the reference dense/attention projections. This is a rough operation proxy, not "
        "CPU latency: recurrent kernels may be much slower, so show factors 0.5/1/4 and "
        "5/10/30 epochs, none selected. Serial one-thread fits; 25% time margin. "
        "Count French first-block dates before each forecast year times fifty series, "
        "plus ETF weekday-count upper proxies, minus the 85-row rolling/lookback/target "
        "warmup per series. Missing industry windows are not subtracted, so sample counts "
        "overcount rather than inspect return values. No training arrays are constructed.\n\n"
        "An annual causal prediction bank needs 22 cold yearly fits per variant (2005–2026). "
        "Fourteen are the real OOS fold forecasters; eight supply earlier controller-training "
        "inputs. Repeated cold prefix construction inside every fold needs 217 fits. Caching "
        "identical causal predictions is an execution option needing cold/cache equivalence; "
        "neither cross-fitted inputs nor their cost may be silently omitted.\n\n"
        "| Variant | Epochs | Kernel factor | 14 OOS fits h | 22-fit bank h | 217 cold fits h |\n"
        "|---|---:|---:|---:|---:|---:|"
    )
    for r in output["forecaster"]["estimates"]:
        text.append(
            f"| {r['variant']} | {r['epochs']} | {r['kernel_factor']} | "
            f"{r['real_14_fold_forecaster_hours']:.2f} | {r['annual_feature_bank_hours']:.2f} | "
            f"{r['cold_repeated_prefix_hours']:.2f} |"
        )
    mids = {
        r["variant"]: r
        for r in output["forecaster"]["estimates"]
        if r["epochs"] == 10 and r["kernel_factor"] == 1.0
    }
    text.append(
        "\n## Combined examples and K decision\n\n"
        "These examples use historical T10 RAM, Study1 controller epochs and an **unselected** "
        "10-epoch/kernel-one forecaster assumption. Add controller + own causal forecast bank, "
        "not just controller hours. They exclude controls/calibration/robustness.\n\n"
        "| Run | Controller h | Forecaster bank h | Combined h |\n|---|---:|---:|---:|"
    )
    for variant in ("A1a", "A1b", "A1c"):
        control = historical_rows[variant]["hours"]
        forecasts = 0 if variant == "A1a" else mids[variant]["annual_feature_bank_hours"]
        text.append(f"| {variant} | {control:.2f} | {forecasts:.2f} | {control + forecasts:.2f} |")
    text.append(
        f"\nFull K controller estimate (three markets): {full_k:.2f} h, exceeding the registered "
        f"10-hour planning trigger. Thus D-052's permitted runtime-only reduction is **Linear + "
        f"Transformer, seeds 0–4**, all three markets: {reduced_k:.2f} controller hours total "
        f"({reduced_k / 3:.2f} per market). Primary A1a/A1b/A1c remain four models/seeds0–9. "
        "Cold K forecasting adds three A1c banks: "
        f"{3 * mids['A1c']['annual_feature_bank_hours']:.2f} h "
        "under the example assumption; reusing identical prior A1c causal forecast predictions "
        "would add zero forecast fits because only C changes, but requires verified equivalence "
        "and later execution approval. Settings/feature inputs stay identical, no K calibration. "
        "Only the explicitly permitted K model/seed reduction is selected.\n\n"
        "The HAR-fallback branch uses the controller estimates plus the disclosed preparation "
        "allowance; it removes LSTM pretraining, not control/calibration costs. Runtime cannot "
        "choose HAR: only the pre-freeze synthetic control can. Additional A1c sleeve selection "
        "and dev LSTM checkpoint/control costs are unmeasured and excluded, never called zero. "
        "A1c is pre-registered but unexecuted if A1a/A1b are not frozen and launched by local "
        "2026-11-28 end of day; K then is unexecuted too.\n"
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
