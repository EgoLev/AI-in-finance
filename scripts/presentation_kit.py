"""Post-hoc exploratory (not pre-registered): presentation assets, never a slide file."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from polish_report import design_figure

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/final"
DEST = ROOT / "docs/presentation"
LABEL = "Post-hoc exploratory (not pre-registered)"
PRETTY = {
    "spy": "SPY",
    "60_40": "60/40",
    "risk_matched": "Risk match",
    "ew": "Equal sleeves",
    "static_optimal": "Static",
    "linear_ensemble": "Linear",
    "mlp_ensemble": "MLP",
    "transformer_ensemble": "Transformer",
    "linear_flat_ensemble": "Linear-flat",
}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(FINAL / name)


def save(fig, name: str, title: str) -> None:
    fig.suptitle(title, fontsize=28, y=0.97)
    fig.text(0.5, 0.015, LABEL, ha="center", fontsize=13)
    fig.tight_layout(rect=(0.015, 0.04, 0.985, 0.94))
    fig.savefig(DEST / f"{name}.png", dpi=300)
    fig.savefig(DEST / f"{name}.svg")
    plt.close(fig)


def figures() -> None:
    plt.rcParams.update(
        {
            "font.size": 20,
            "axes.titlesize": 22,
            "axes.labelsize": 20,
            "legend.fontsize": 16,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "svg.fonttype": "none",
        }
    )
    wealth = read("wealth.csv")
    fig, ax = plt.subplots(figsize=(16, 9))
    for name in (
        "spy",
        "ew",
        "60_40",
        "risk_matched",
        "static_optimal",
        "linear_ensemble",
        "mlp_ensemble",
        "transformer_ensemble",
        "linear_flat_ensemble",
    ):
        ax.plot(
            pd.to_datetime(wealth.date),
            wealth[name],
            label=PRETTY[name],
            linewidth=3 if name in ("spy", "static_optimal", "transformer_ensemble") else 1.5,
        )
    ax.set(ylabel="Net wealth (initial = 1)", xlabel="Holding-period exit")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(alpha=0.2)
    save(fig, "wealth", "Passive benchmarks put the learned-policy results in perspective")
    primary = json.loads((FINAL / "primary.json").read_text("utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    for i, metric in enumerate(("delta_sharpe", "delta_ceq")):
        row = next(r for r in primary["primary_cis"] if r["metric"] == metric and r["block"] == 8)
        scale = 100 if i else 1
        axes[i].errorbar(
            [row["estimate"] * scale],
            [0],
            xerr=[
                [(row["estimate"] - row["lower"]) * scale],
                [(row["upper"] - row["estimate"]) * scale],
            ],
            fmt="o",
            markersize=12,
            capsize=10,
            linewidth=3,
        )
        axes[i].axvline(0, color="gray", linestyle="--")
        axes[i].set(
            yticks=[],
            xlabel="Annualized CEQ difference (pp)" if i else "Sharpe difference",
            title=f"{row['estimate'] * scale:+.3f}\n95% CI [{row['lower'] * scale:+.3f}, "
            f"{row['upper'] * scale:+.3f}]",
        )
    save(fig, "primary", "Transformer minus static: both primary intervals include zero")
    cis = read("posthoc/benchmark_cis.csv")
    names = [
        "ew",
        "static_optimal",
        "linear_ensemble",
        "mlp_ensemble",
        "transformer_ensemble",
        "linear_flat_ensemble",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
    for ax, metric, scale in zip(axes, ("sharpe", "ceq"), (1, 100), strict=True):
        for i, name in enumerate(names):
            if name == "static_optimal":
                ax.plot(0, i, "s", color="gray", markersize=9)
                continue
            row = cis.loc[
                (cis.model == name) & (cis.benchmark == "static_optimal") & (cis.metric == metric)
            ].iloc[0]
            ax.errorbar(
                row.estimate * scale,
                i,
                xerr=[[(row.estimate - row.lower) * scale], [(row.upper - row.estimate) * scale]],
                fmt="o",
                capsize=6,
                markersize=8,
            )
        ax.axvline(0, color="gray", linestyle="--")
        ax.set(
            yticks=range(len(names)),
            yticklabels=[PRETTY[n] for n in names],
            xlabel="CEQ difference vs static (pp)"
            if scale == 100
            else "Sharpe difference vs static",
        )
    axes[0].invert_yaxis()
    save(fig, "ladder", "Complexity does not yield a detectable increment over static")
    null = read("placebo.csv")
    intensity = read("posthoc/placebo_intensity.csv")
    analysis = json.loads((FINAL / "posthoc/analysis.json").read_text("utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 9))
    for i, (key, scale, label) in enumerate(
        (("delta_sharpe", 1, "Sharpe vs static"), ("delta_ceq", 100, "CEQ vs static (pp)"))
    ):
        axes[i].hist(null[key] * scale, bins=30, color="#779dbb")
        axes[i].axvline(primary[key] * scale, color="#b34236", linewidth=3)
        axes[i].set(
            xlabel=label, title=f"Performance rank\n{primary['placebo_percentiles'][i]:.1f}%"
        )
    axes[2].hist(intensity.mean_l1, bins=30, color="#779dbb")
    axes[2].axvline(analysis["transformer_intensity"], color="#b34236", linewidth=3)
    axes[2].set(
        xlabel="Mean L1 allocation distance", title="Exploratory intensity\nNot intensity matched"
    )
    axes[0].set_ylabel("Registered placebo draws")
    save(fig, "placebo", "Registered placebo performance and unmatched allocation intensity")
    anchor = read("posthoc/static_anchor.csv")
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    bottom = np.zeros(len(anchor))
    for sleeve in ("A", "B", "C"):
        axes[0].bar(anchor.year, anchor[sleeve], bottom=bottom, label=sleeve)
        bottom += anchor[sleeve]
    axes[0].set(ylabel="Static sleeve weight", ylim=(0, 1.05))
    axes[0].legend(ncol=3, loc="upper left")
    axes[1].plot(anchor.year, anchor.train_sharpe, "o-", label="Training replay")
    axes[1].plot(anchor.year, anchor.oos_sharpe, "o-", label="OOS continuous costs")
    axes[1].axhline(0, color="gray", linewidth=1)
    axes[1].set(ylabel="Sharpe", xlabel="Execution-year fold", xticks=anchor.year)
    axes[1].legend(ncol=2)
    save(fig, "static_anchor", "The optimized static anchor varies substantially across folds")
    a = read("allocations.csv").query("policy == 'transformer_ensemble'")
    fig, ax = plt.subplots(figsize=(16, 9))
    im = ax.imshow(
        a[["A", "B", "C"]].to_numpy().T,
        interpolation="nearest",
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="viridis",
    )
    idx = np.linspace(0, len(a) - 1, 8, dtype=int)
    ax.set(
        yticks=range(3),
        yticklabels=["A: momentum", "B: inverse volatility", "C: SPY"],
        xticks=idx,
        xticklabels=a.execution.iloc[idx].str[:4],
        xlabel="Execution year",
    )
    fig.colorbar(im, ax=ax, label="Sleeve target weight")
    save(fig, "transformer_heatmap", "Transformer ensemble allocations; nearest-neighbor rendering")
    case = read("case2022_returns.csv")
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 2)
    top = fig.add_subplot(grid[0, :])
    lower = [fig.add_subplot(grid[1, i]) for i in range(2)]
    execution = pd.to_datetime(case.execution)
    weekly = read("weekly_returns.csv")
    exits = pd.to_datetime(weekly.loc[weekly.execution.isin(case.execution), "exit"])
    dates = pd.DatetimeIndex([execution.iloc[0], *exits])
    for name in ("transformer_ensemble", "static_optimal", "linear_ensemble"):
        top.plot(dates, np.r_[1, (1 + case[name]).cumprod()], label=PRETTY[name], linewidth=2)
        weights = read(f"case2022_allocations_{name}.csv")
        for ax, sleeve in zip(lower, ("A", "C"), strict=True):
            ax.plot(execution, weights[sleeve], label=PRETTY[name], linewidth=2)
            ax.set(ylabel=f"Sleeve {sleeve} weight", ylim=(-0.02, 1.02))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
            ax.set_xlabel("Target date (case year)")
    top.set_ylabel("Case-year net wealth")
    top.legend(ncol=3)
    save(fig, "case2022", "2022: C-to-A variation, with no Transformer B-to-A shift")
    weekday = read("weekdays.csv").query("policy == 'static_optimal'").sort_values("weekday")
    fig, ax = plt.subplots(figsize=(16, 9))
    bars = ax.bar(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
        weekday.sharpe,
        color=["#7299b8"] * 4 + ["#b34236"],
    )
    ax.bar_label(bars, fmt="%.3f", padding=6, fontsize=22)
    ax.set(ylabel="Static policy Sharpe", ylim=(0, weekday.sharpe.max() * 1.2))
    save(fig, "weekday_static", "Static weekday variation exceeds the primary timing increment")
    design_figure(DEST / "design.png", presentation=True)


def text_kit() -> None:
    primary = json.loads((FINAL / "primary.json").read_text("utf-8"))
    analysis = json.loads((FINAL / "posthoc/analysis.json").read_text("utf-8"))
    bench = read("posthoc/benchmarks.csv").set_index("policy")
    cases = read("case2022_shifts.csv").set_index("policy")
    ci = [r for r in primary["primary_cis"] if r["block"] == 8]
    weekday = read("weekdays.csv").query("policy == 'static_optimal'").set_index("weekday")
    d = analysis["timing_tilt"]
    context = json.loads((FINAL / "study_context.json").read_text("utf-8"))
    hours = context["t10"]["interruption_investigation"]["session_time_lower_bound_hours"]
    slides = [
        (
            "Question and answer",
            "wealth",
            [
                "Can learned sleeve timing beat a static mix?",
                "No detectable primary increment; passive references are strong.",
            ],
            f"ΔSharpe {primary['delta_sharpe']:+.5f}; ΔCEQ {primary['delta_ceq'] * 100:+.4f} pp.",
            "results/final/primary.json",
            "Open with the economic question and measured uncertainty. 1 minute.",
        ),
        (
            "Data, sleeves and chronology",
            "design",
            [
                "Fixed momentum, inverse-volatility and SPY sleeves.",
                "Decision close, next-open execution; train history expands.",
            ],
            f"{primary['periods']} holdings; {primary['execution_start'][:10]} "
            f"to {primary['last_exit'][:10]}.",
            "results/final/primary.json",
            "Walk through one decision and one annual fold. 1.5 minutes.",
        ),
        (
            "Integrity before results",
            "design",
            [
                "Train-only normalization; purged training exits.",
                "Frozen accounting tests, controls, immutable hashes and all seeds.",
            ],
            "CPU, float64; original source and protocol hashes retained.",
            "results/final/study_context.json; results/t10_manifest_summary.json",
            "Distinguish synthetic signal controls from real-market evidence. 1 minute.",
        ),
        (
            "Primary estimate and uncertainty",
            "primary",
            [
                "Both paired confidence intervals include zero.",
                "Use annualized CEQ percentage points, not weekly units.",
            ],
            f"Sharpe {ci[0]['estimate']:+.5f} [{ci[0]['lower']:+.5f}, {ci[0]['upper']:+.5f}]; "
            f"CEQ {ci[1]['estimate'] * 100:+.4f} "
            f"[{ci[1]['lower'] * 100:+.4f}, {ci[1]['upper'] * 100:+.4f}] pp.",
            "results/final/confidence_intervals.csv (Transformer/static, block=8)",
            "Explain paired stationary bootstrap; absence of detection is not "
            "proof of no signal. 1.5 minutes.",
        ),
        (
            "Complexity ladder",
            "ladder",
            [
                "No detectable benefit from additional complexity.",
                "All seed ensembles retained; flattened Linear is secondary.",
            ],
            "; ".join(
                f"{PRETTY[n]} Sharpe {bench.loc[n, 'sharpe']:.4f}"
                for n in (
                    "static_optimal",
                    "linear_ensemble",
                    "mlp_ensemble",
                    "transformer_ensemble",
                    "linear_flat_ensemble",
                )
            ),
            "results/final/ladder.csv; results/final/posthoc/benchmark_cis.csv",
            "The plotted CIs are common-static exploratory comparisons; "
            "adjacent registered CIs remain in the report. 1.5 minutes.",
        ),
        (
            "Why not buy SPY?",
            "wealth",
            [
                "Show SPY, equal sleeves and balanced equity/bonds.",
                "Static optimization is a difficult benchmark estimation problem.",
            ],
            "; ".join(
                f"{PRETTY[n]} Sharpe {bench.loc[n, 'sharpe']:.4f}"
                for n in ("spy", "ew", "60_40", "risk_matched")
            ),
            "results/final/posthoc/benchmarks.csv; benchmark_cis.csv",
            "Passive selection was not changed; additional inference is post-"
            "hoc and not multiplicity adjusted. 1.5 minutes.",
        ),
        (
            "What did the static anchor learn?",
            "static_anchor",
            [
                "Anchor allocations move between folds.",
                "Training Sharpe is not an unbiased forecast of test Sharpe.",
            ],
            f"Static Friday Sharpe {weekday.loc[4, 'sharpe']:.3f}; "
            f"Monday {weekday.loc[0, 'sharpe']:.3f}.",
            "results/final/posthoc/static_anchor.csv; results/final/weekdays.csv",
            "Estimation error is consistent with the pattern, not causally "
            "established. Mention DeMiguel et al. 1 minute.",
        ),
        (
            "Placebo and allocation intensity",
            "placebo",
            [
                "Registered performance null is preserved.",
                "It does not match the learned policy's allocation intensity.",
            ],
            f"Performance percentiles {primary['placebo_percentiles'][0]:.1f}% / "
            f"{primary['placebo_percentiles'][1]:.1f}%; "
            f"mean L1 {analysis['transformer_intensity']:.4f} "
            f"vs {analysis['placebo_intensity_mean']:.4f}.",
            "results/final/primary.json; results/final/posthoc/analysis.json",
            "Distinguish the intensity rank from performance percentiles. Do "
            "not claim a redesigned placebo test. 1.5 minutes.",
        ),
        (
            "Timing versus average tilt",
            "transformer_heatmap",
            [
                "Fold-average allocations are a descriptive counterfactual.",
                "They use that fold's OOS weights and cannot be traded ex ante.",
            ],
            f"Timing ΔSharpe {d['timing_delta_sharpe']:+.4f}, "
            f"ΔCEQ {d['timing_delta_ceq'] * 100:+.3f} pp; "
            f"tilt {d['tilt_delta_sharpe']:+.4f}, {d['tilt_delta_ceq'] * 100:+.3f} pp.",
            "results/final/posthoc/timing_tilt.csv (full_path)",
            "This decomposes metrics, not causal mechanisms. Refer to HAC "
            "attribution table if asked. 1.5 minutes.",
        ),
        (
            "Crisis case and robustness",
            "case2022",
            [
                "No Transformer B-to-A shift in the registered case.",
                "All costs, weekdays, folds and seeds remain available.",
            ],
            "2022 net return: Transformer "
            f"{cases.loc['transformer_ensemble', 'case_net_return']:.2%}, "
            f"static {cases.loc['static_optimal', 'case_net_return']:.2%}, "
            f"Linear {cases.loc['linear_ensemble', 'case_net_return']:.2%}.",
            "results/final/case2022_shifts.csv; posthoc/case2022.csv; weekdays.csv",
            "Use weekday_static.png as a backup figure. Case year is fixed, "
            "not selected for a favorable result. 1 minute.",
        ),
        (
            "Conclusion, limitations and reproducibility",
            "primary",
            [
                "No detectable learned timing value; complexity did not help.",
                "One dependent historical sample; saturation and unmatched placebo"
                " limit interpretation.",
                "Offline report reproduction; transparent human-relayed LLM contributions.",
            ],
            f"Original observed training-session time ≥{hours:.6f} h.",
            "results/final/study_context.json; docs/LLM_USE.md",
            "Close on evidence and limitations, not a trading recommendation. "
            "Names and team verification remain pending. 1 minute.",
        ),
    ]
    outline = [
        f"# Presentation outline\n\n{LABEL}\n\n"
        "Eleven slides for approximately fifteen minutes. This is an outline, not a slide file.\n"
    ]
    for i, (title, figure, bullets, numbers, source, notes) in enumerate(slides, 1):
        outline.append(
            f"## Slide {i}: {title}\n\n"
            + "\n".join(f"- {b}" for b in bullets)
            + f"\n\nFigure: `{figure}.png` (also SVG).\n\nExact values: {numbers}\n\n"
            + f"Source artifact: `{source}`.\n\nSpeaker notes: {notes}\n"
        )
    (DEST / "slides_outline.md").write_text("\n".join(outline), encoding="utf-8", newline="\n")
    questions = [
        (
            "Why not buy SPY?",
            f"SPY Sharpe {bench.loc['spy', 'sharpe']:.4f} exceeds Transformer "
            f"{bench.loc['transformer_ensemble', 'sharpe']:.4f}. "
            "Both new paired SPY intervals are negative. "
            "The original question tested incremental timing, not superiority "
            "to equity. [posthoc/benchmarks.csv; benchmark_cis.csv]",
        ),
        (
            "Why is the static mix weak?",
            "Utility optimization is not Sharpe maximization; estimated "
            "means/covariances and changing regimes can hurt OOS allocations. "
            "The pattern is consistent with estimation error, not its causal "
            "proof. [posthoc/static_anchor.csv; ladder.csv; DeMiguel et al. "
            "citation in posthoc/editorial.json]",
        ),
        (
            "Is the placebo comparable?",
            f"It uses the same anchor, projection and simulator, but mean L1 is "
            f"{analysis['placebo_intensity_mean']:.4f} "
            f"vs Transformer {analysis['transformer_intensity']:.4f}. "
            "It is not intensity matched; the null is retained, not tuned "
            "after inspection. [posthoc/analysis.json; primary.json]",
        ),
        (
            "Why weekly?",
            "It is the pre-registered decision frequency, limiting turnover "
            "and matching the allocation question. "
            "There was no OOS frequency search; lower frequency also limits "
            "independent information. [docs/PROTOCOL.md schedule]",
        ),
        (
            "How is look-ahead prevented?",
            "Date-guarded reads, causal feature tests, train-only normalization, purged exits, "
            "decision-close/next-open timing and frozen accounting judges. "
            "[docs/TEST_PLAN.md; verification.json]",
        ),
        (
            "Why a Transformer for three sleeves?",
            "The temporal input, rather than output dimension, motivates attention. "
            "Last-day and flattened baselines test whether sequence structure "
            "adds value; current evidence does not detect it. "
            "[study_context.json; ladder.csv]",
        ),
        (
            "What would change the conclusion?",
            "Independent prospective evidence under a new preregistration, "
            "with economically relevant increments "
            "and uncertainty excluding zero, could change it. Do not tune this"
            " OOS history or reinterpret a passing synthetic control as real "
            "alpha. [primary.json; docs/PROTOCOL.md]",
        ),
        (
            "How were LLMs used?",
            "Claude supplied human-relayed, approved design/review/request "
            "texts; Codex implemented and verified repository work. "
            "Humans remain accountable, with team verification pending. "
            "[docs/LLM_USE.md; llm_use.md]",
        ),
        (
            "Does a CI containing zero prove no signal?",
            "No. It bounds uncertainty under the registered resampling design;"
            " the sign of the incremental effect "
            "is not detected. Dependence and sample scarcity limit power. "
            "[primary.json; confidence_intervals.csv]",
        ),
        (
            "What is CEQ?",
            "Annualized mean weekly net return minus the frozen lambda times "
            "sample return variance. It is a mean-variance utility "
            "approximation and differs from Sharpe. [study_context.json "
            "protocol; docs/DECISIONS.md D-042]",
        ),
        (
            "Why paired block bootstrap?",
            "Identical indices preserve model/benchmark/risk-free pairing; "
            "geometric blocks retain short dependence. "
            "The registered block sensitivities are reported without choosing "
            "a favorable one. [primary.json bootstrap; "
            "confidence_intervals.csv]",
        ),
        (
            "Are seed ensembles selected?",
            "No: average all admitted seed sleeve targets first, then simulate"
            " once. Every individual seed is reported; "
            "Linear and Linear-flat are identical across seeds by their "
            "deterministic zero-head setup. [ladder.csv; allocations.csv; "
            "D-022]",
        ),
        (
            "What does simplex saturation imply?",
            "Exact vertices show concentrated decisions and flat projection "
            "regions; individual Transformer seeds "
            "are much more extreme than the ensemble. Ensembling smooths "
            "weights without establishing timing skill. [ladder.csv "
            "vertex_share; seed_distribution.csv]",
        ),
        (
            "Is fold-mean tilt tradable?",
            "No: each fold's complete OOS target mean uses future decisions "
            "within that fold. It is explicitly descriptive. "
            "Both component differences telescope to the original increment, "
            "without causal identification. [posthoc/timing_tilt.csv; "
            "analysis.json]",
        ),
        (
            "Is the HAC intercept alpha?",
            "It is a descriptive conditional intercept against one "
            "contemporaneous equity factor; omitted exposures and uncertainty "
            "remain. "
            "HAC uses Bartlett lag eight, no small-sample multiplier, and "
            "annualizes intercept/SE linearly. [posthoc/attribution.csv; "
            "D-048]",
        ),
        (
            "Did the model rotate B to A in the crisis?",
            "Not Transformer: B stays zero throughout the registered case. "
            "C-to-A moves and mean weights "
            "are separate post-hoc descriptions, not evidence of foresight. "
            "[case2022_shifts.csv; posthoc/case2022.csv]",
        ),
        (
            "Were costs and weekdays selected?",
            "No: all registered costs and non-neural weekdays remain. Monday "
            "holiday weeks can be skipped, "
            "so sample counts differ by the frozen calendar rule. "
            "[cost_sensitivity.csv; weekdays.csv; D-044]",
        ),
        (
            "Can a grader reproduce without the raw run?",
            "Yes: committed final artifacts and snapshot suffice for report-only execution. "
            "Full training is a separate human command and was not run for "
            "polish. Original raw runs are gitignored. [README.md; "
            "scripts/reproduce.py]",
        ),
    ]
    qa = [
        f"# Examiner preparation\n\n{LABEL}\n\n"
        "Artifact references below are relative to results/final unless a "
        "repository path is shown.\n"
    ]
    for i, (question, answer) in enumerate(questions, 1):
        qa.append(f"## {i}. {question}\n\n{answer}\n")
    (DEST / "qa_prep.md").write_text("\n".join(qa), encoding="utf-8", newline="\n")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    figures()
    text_kit()
    inventory()


def inventory() -> None:
    """Normalize new SVG packaging before raw-byte hashing; preserve original final artifacts."""
    for path in DEST.glob("*.svg"):
        path.write_text(path.read_text("utf-8"), encoding="utf-8", newline="\n")
    inventory = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(DEST.iterdir())
        if p.is_file() and p.name != "artifacts.json"
    }
    (DEST / "artifacts.json").write_text(
        json.dumps({"analysis_status": LABEL, "sha256": inventory}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
