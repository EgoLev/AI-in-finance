"""Post-hoc exploratory (not pre-registered): artifact-based paper and audited numeric prose."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/final"
POST = FINAL / "posthoc"
LABEL = "Post-hoc exploratory (not pre-registered)"


def resolve(source: str, selector: str):
    path = FINAL / source
    if path.suffix == ".json":
        value = json.loads(path.read_text("utf-8"))
        for key in selector.split("/"):
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value
    table = pd.read_csv(path)
    *filters, field = selector.split("/")
    for condition in filters:
        if "~" in condition:
            key, prefix = condition.split("~", 1)
            table = table.loc[table[key].astype(str).str.startswith(prefix)]
            continue
        key, val = condition.split("=", 1)
        table = table.loc[table[key].astype(str) == val]
    if field.startswith("min:"):
        return float(table[field[4:]].min())
    if field.startswith("max:"):
        return float(table[field[4:]].max())
    assert len(table) == 1, (source, selector)
    return table.iloc[0][field]


def design_figure(target: Path, *, presentation: bool = False) -> None:
    """Explain original chronology and allocation map without creating a research observation."""
    plt.rcParams.update({"font.size": 18 if presentation else 13})
    fig, ax = plt.subplots(figsize=(16, 9) if presentation else (12.8, 7.2))
    ax.set(xlim=(0, 12.8), ylim=(0, 7.2))
    ax.axis("off")
    boxes = [
        (0.4, 4.7, 3.4, 1.3, "Past data only\nTrain normalizer + anchor\nTrain controllers"),
        (4.5, 4.7, 3.3, 1.3, "Next calendar-year test\nClose decision\nNext-open execution"),
        (
            8.5,
            4.7,
            3.8,
            1.3,
            "Expand history; repeat\nStitch all test targets\nSimulate once with costs",
        ),
        (
            0.4,
            1.5,
            3.4,
            1.5,
            "Daily causal sequence\nController scores g(x)\nZero output head at init",
        ),
        (4.5, 1.5, 3.3, 1.5, "Frozen static anchor a*\n+ centered softmax\nSimplex projection"),
        (8.5, 1.5, 3.8, 1.5, "Sleeve weights a\nAsset weights p = a Q\nShared portfolio simulator"),
    ]
    for x, y, w, h, label in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", facecolor="#e5eef5", edgecolor="#34516c"
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=18 if presentation else 14,
        )
    for y in (5.35, 2.25):
        for x1, x2 in ((3.9, 4.4), (7.9, 8.4)):
            ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="->", mutation_scale=20))
    ax.text(6.4, 6.8, "Walk-forward evaluation and residual controller", ha="center", fontsize=21)
    ax.text(6.4, 3.7, "No test-year information enters training or calibration", ha="center")
    ax.text(6.4, 0.55, LABEL, ha="center", fontsize=12)
    fig.tight_layout()
    fig.savefig(target, dpi=300 if presentation else 160)
    if presentation:
        fig.savefig(target.with_suffix(".svg"))
    plt.close(fig)


def report_images() -> None:
    design_figure(POST / "design.png")
    alloc = pd.read_csv(FINAL / "allocations.csv")
    for name in (
        "static_optimal",
        "linear_ensemble",
        "mlp_ensemble",
        "transformer_ensemble",
        "linear_flat_ensemble",
    ):
        a = alloc.loc[alloc.policy == name]
        fig, ax = plt.subplots(figsize=(12.8, 3.8))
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
            yticklabels=["A", "B", "C"],
            xticks=idx,
            xticklabels=a.execution.iloc[idx].str[:4],
            title=f"{name} | {LABEL}",
        )
        fig.colorbar(im, ax=ax, label="Sleeve target weight")
        fig.tight_layout()
        fig.savefig(POST / f"heatmap_{name}.png", dpi=160)
        plt.close(fig)


def render_cells() -> tuple[list, list[dict]]:
    claims = []

    def c(source: str, selector: str, fmt: str = "", scale: float = 1) -> str:
        value = resolve(source, selector)
        text = format(value * scale if isinstance(value, (float, int)) else value, fmt)
        claims.append(dict(source=source, selector=selector, format=fmt, scale=scale, text=text))
        return text

    def p(selector: str, fmt: str = "+.4f", scale: float = 1) -> str:
        return c("primary.json", selector, fmt, scale)

    def b(policy: str, field: str = "sharpe", fmt: str = ".3f") -> str:
        return c("posthoc/benchmarks.csv", f"policy={policy}/{field}", fmt)

    def a(key: str, fmt: str = ".4f", scale: float = 1) -> str:
        return c("posthoc/analysis.json", key, fmt, scale)

    def ctx(selector: str, fmt: str = "") -> str:
        return c("study_context.json", selector, fmt)

    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md(
            f"# {c('posthoc/editorial.json', 'title')}\n\n"
            f"**{c('posthoc/editorial.json', 'course')}**  \n"
            f"Team: {c('posthoc/editorial.json', 'team')}  \n"
            f"Date: {c('posthoc/editorial.json', 'date')}\n\n"
            f"*{LABEL}: revised presentation and all additional analyses.* "
            "The registered study and its original artifacts are preserved."
        ),
        md(
            "## Executive summary\n\n"
            "We ask whether learned allocation among fixed strategy sleeves adds value beyond an "
            "optimized static mix. "
            f"A frozen expanding-window study evaluates {p('periods', 'd')} weekly holding periods "
            "with transaction costs, a complexity ladder and paired block inference. "
            f"Transformer ensemble minus static gives ΔSharpe {p('delta_sharpe')} "
            f"(CI [{p('primary_cis/0/lower')}, {p('primary_cis/0/upper')}]) and annualized ΔCEQ "
            f"{p('delta_ceq', '+.3f', 100)} percentage points "
            f"(CI [{p('primary_cis/1/lower', '+.3f', 100)}, "
            f"{p('primary_cis/1/upper', '+.3f', 100)}]), so neither increment is detectable. "
            f"The post-hoc passive comparison gives SPY Sharpe {b('spy')}, equal-weight sleeves "
            f"{b('ew')} and static {b('static_optimal')}. "
            "The ladder provides no evidence that greater model complexity improved performance. "
            "The main limitation is one dependent historical sample with weak financial signal; "
            "the post-hoc decomposition and unmatched placebo intensity further "
            "limit interpretation."
        ),
        code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image

ROOT = Path.cwd()
FINAL = ROOT / "results/final"
POST = FINAL / "posthoc"


def doc(name):
    return json.loads((FINAL / name).read_text(encoding="utf-8"))


def table(name):
    return pd.read_csv(FINAL / name)


def image(name):
    display(Image(filename=str(FINAL / name)))


primary = doc("primary.json")
context = doc("study_context.json")
names = table("posthoc/benchmarks.csv").policy.tolist()
"""),
        md(
            "## Question and hypotheses\n\n"
            "Does a Transformer add net out-of-sample value through market-dependent sleeve "
            "allocations, beyond the same-fold optimized static allocation? The primary estimands "
            "are annualized net Sharpe and certainty-equivalent return differences."
            " Positive changes "
            "would support incremental value, while intervals spanning zero leave "
            "its sign uncertain. "
            "The ordered ladder separates static optimization, last-day nonlinear capacity and "
            "sequence inputs; the flattened Linear is a secondary check. We report "
            "all seeds, folds "
            "and registered sensitivities rather than selecting a favorable comparison."
        ),
        md(
            "## Data and sleeves\n\n"
            "The committed snapshot contains SPY, IEF, GLD and SHY, with IRX as the"
            " risk-free proxy. "
            "Raw prices and ex-date dividends construct total returns; adjusted prices serve only "
            "an independent cross-check. Sleeve A is relative time-series momentum with inverse "
            "volatility and defensive SHY residuals; B is capped inverse volatility"
            " with water-filling; "
            "C holds SPY. Equal weight means equal sleeve weights, not equal ETF weights. "
            "The passive references are equity, balanced equity/bonds and a development-calibrated "
            "SPY/SHY risk match. Their weights and complete performance are reported alongside the "
            "learned models, without recalibration."
        ),
        code("""
display(context["snapshot"])
display(
    pd.DataFrame(context["protocol"]["sleeves"]).T
    if "sleeves" in context["protocol"]
    else context["protocol"]["features"]
)
display(context["lambda_calibration"])
"""),
        md(
            "## Design\n\n"
            "Each execution-year test fold uses an expanding historical training window with "
            "training holdings purged if their exits cross the training boundary. A close-of-day "
            "decision executes at the next trading open and earns returns from that open onward. "
            "All targets are stitched before one simulator accounts for drift, turnover and "
            "multiplicative costs, including across fold boundaries. The residual controller adds "
            "a centered softmax displacement to a frozen same-fold static sleeve "
            "anchor, then projects "
            "onto the simplex; its zero output head initially reproduces that anchor exactly. "
            "The ensemble averages sleeve allocations before simulation, not performance metrics. "
            "Development-only validation loss selected the frozen learning settings."
        ),
        code("""
image("posthoc/design.png")
display(pd.DataFrame(context["training_selected"]).T)
display(context["protocol"]["training"])
display(context["protocol"]["evaluation"])
"""),
        md(
            "## Integrity safeguards\n\n"
            "Time-guarded data access, causal feature poisoning tests, train-only "
            "normalization and "
            "independent accounting judges precede real evaluation. The protocol freeze predates "
            "the real OOS results. Synthetic positives, noise and overfit controls determine model "
            "admission; MLP-flat and LSTM remain excluded with their failures "
            "retained. The primary "
            "suspicious-result guards passed. CPU determinism, double precision and"
            " atomic immutable "
            "publication support reproducibility. Human-requested laptop shutdowns caused the T10 "
            "stops; exact stop times are unknown and no partial archive was used. "
            "Linear and Linear-flat are identical across seeds: zero-initialized output maps and "
            "no stochastic layers make those fits deterministic (decision D-022)."
        ),
        code("""
checks = []
for stage in ["t06", "t07"]:
    for model, controls in context["controls"][stage]["metrics"].items():
        for control, result in controls.items():
            checks.append(
                {"stage": stage, "model": model, "control": control, **result}
            )
display(pd.DataFrame(checks))
display(table("ladder.csv").query("status == 'excluded'"))
"""),
        md(
            "## Results: primary and complexity ladder\n\n"
            "The primary confidence intervals span zero, providing no detectable "
            "value from learned "
            "timing relative to the optimized static benchmark. This is a statement about the "
            "uncertainty of the registered incremental estimands, not proof that "
            "all timing signals "
            "are absent. More complexity did not help detectably. Placebo "
            "performance percentiles are "
            f"{p('placebo_percentiles/0', '.1f')}% for Sharpe and "
            f"{p('placebo_percentiles/1', '.1f')}% for CEQ; "
            "they are ranks within the registered null, "
            "not posterior probabilities. All ladder comparisons and block sensitivities follow."
        ),
        code("""
display(table("ladder.csv").query("policy in @names"))
display(table("confidence_intervals.csv"))
image("placebo.png")
"""),
        md(
            "## Results: passive benchmarks\n\n"
            f"**{LABEL}.** SPY, balanced equity/bonds, "
            "the frozen risk match and equal-weight sleeves "
            "share the saved Friday calendar and accounting convention. Both Transformer-minus-SPY "
            "and static-minus-SPY paired intervals are below zero on Sharpe and CEQ. "
            "This comparison puts the original incremental question in perspective; it does not "
            "replace the pre-registered primary benchmark or select a new strategy."
        ),
        code("""
display(table("posthoc/benchmarks.csv"))
display(table("posthoc/benchmark_cis.csv").query("benchmark == 'spy'"))
image("posthoc/wealth.png")
"""),
        md(
            "## Robustness\n\n"
            "Registered cost sensitivities re-price saved targets without refitting. All weekdays "
            "are retained for non-neural policies; Monday holidays can skip decisions under the "
            "frozen rule, so weekday sample counts differ. Every seed and fold is "
            "reported, together "
            "with exact vertex shares and concentration in the largest positive and"
            " negative paired "
            "weeks. Contributions are descriptive and no influential week is removed. Allocation "
            "heatmaps use nearest-neighbor interpolation so the image does not "
            "smooth weekly targets."
        ),
        code("""
display(table("cost_sensitivity.csv").query("policy in @names"))
display(table("weekdays.csv"))
display(table("seed_distribution.csv"))
display(table("concentration.csv").query("policy in @names"))
display(table("concentration_weeks.csv").query("policy == 'transformer_ensemble'"))
for name in names:
    target = POST / f"heatmap_{name}.png"
    if target.exists():
        display(Image(filename=str(target)))
"""),
        md(
            "## Crisis-year case study\n\n"
            f"The fixed {c('posthoc/editorial.json', 'case_year', 'd')} "
            "window uses execution-year membership and continuous-path costs. "
            "Transformer sleeve B is zero throughout that case, so there is no "
            "B-to-A shift to claim. "
            "The supplemental C-to-A counts require a simultaneous rise in A and fall in C between "
            "adjacent case weeks, and omit the transition into the first case week. Mean weights "
            "describe the entire case, rather than selected endpoints. These are descriptions of "
            "realized paths and do not establish anticipation or causation."
        ),
        code("""
display(table("case2022_returns.csv"))
display(table("case2022_shifts.csv"))
display(table("posthoc/case2022.csv"))
image("case2022_wealth.png")
for name in ["transformer_ensemble", "static_optimal", "linear_ensemble"]:
    display(table(f"case2022_allocations_{name}.csv"))
    image(f"case2022_allocations_{name}.png")
    image(f"case2022_exposures_{name}.png")
"""),
        md(
            "## Post-hoc exploratory analyses\n\n"
            f"**{LABEL}.** Regressing each learned-minus-static weekly net-return difference on "
            "SPY weekly excess return separates a descriptive market slope from a conditional "
            "intercept. The HAC sandwich uses Bartlett weights, the registered block length as lag "
            "length, and no small-sample correction. Intercepts and their standard errors are "
            "annualized linearly; slopes remain dimensionless. These regressions do not identify "
            "causal alpha and are not new predictive fits.\n\n"
            f"For Transformer, the full-path timing component is ΔSharpe "
            f"{a('timing_tilt/timing_delta_sharpe', '+.4f')} and ΔCEQ "
            f"{a('timing_tilt/timing_delta_ceq', '+.3f', 100)} percentage points; "
            "the tilt component "
            f"is {a('timing_tilt/tilt_delta_sharpe', '+.4f')} and "
            f"{a('timing_tilt/tilt_delta_ceq', '+.3f', 100)} percentage points. "
            "Each fold-mean uses that fold's OOS weights: this is a descriptive decomposition, "
            "not a tradable strategy. Differences telescope as metric differences but are not "
            "causal contributions.\n\n"
            f"Transformer mean L1 distance from its anchor is {a('transformer_intensity')}, versus "
            f"the placebo mean {a('placebo_intensity_mean')}; its intensity rank is "
            f"{a('intensity_percentile', '.1f')}%. The registered placebo therefore does not match "
            "the learned policy's allocation intensity. This descriptive intensity "
            "rank is distinct "
            "from the registered performance percentiles, and motivates caution rather than a "
            "redesigned null. Static training diagnostics reuse saved anchors with "
            "no optimization; "
            "training paths start at zero turnover while OOS folds retain continuous-path costs."
        ),
        code("""
display(table("posthoc/attribution.csv"))
display(table("posthoc/timing_tilt.csv"))
display(table("posthoc/static_anchor.csv"))
display(table("posthoc/placebo_intensity.csv").mean(numeric_only=True))
"""),
        md(
            "## Discussion and course concepts\n\n"
            "There is no detectable value from learned timing, and more complexity did not help "
            "detectably. The optimized static mix underperformed equal-weight sleeves and SPY on "
            "Sharpe, consistent with estimation error in mean-variance optimization. This is "
            "consistent with the diversification evidence of DeMiguel, Garlappi and Uppal "
            f"({c('posthoc/editorial.json', 'citation').split('(')[1].split(')')[0]}), rather than "
            "a causal test of estimation error in this dataset. Static optimization targets "
            "mean-variance utility rather than Sharpe, so its higher CEQ than equal"
            " weight also matters. "
            f"Static Friday Sharpe {b('static_optimal')} versus Monday "
            f"{c('weekdays.csv', 'weekday=0/policy=static_optimal/sharpe', '.3f')} "
            "illustrates weekday "
            "variation exceeding the primary effect. Individual Transformer seeds sit at exact "
            "simplex vertices in "
            f"{c('ladder.csv', 'policy~transformer_seed_/min:vertex_share', '.0%')} to "
            f"{c('ladder.csv', 'policy~transformer_seed_/max:vertex_share', '.0%')} of weeks; "
            "the full seed distribution follows in the appendix. Projection saturation "
            "and seed averaging must be considered when interpreting a smooth ensemble.\n\n"
            "**Financial data:** weak signal, serial dependence, regime shifts and costs make "
            "financial learning difficult and block uncertainty essential.\n\n"
            "**Validation discipline:** temporal splits, purged exits and train-only statistics "
            "separate parameter learning, development calibration and final evaluation.\n\n"
            "**Learning rates:** the logarithmic development grid was fixed in advance; no rate "
            "was changed after seeing OOS performance. AdamW uses decoupled weight decay.\n\n"
            "**Regularization:** controller decay, dropout where applicable, frozen"
            " epoch checkpoints "
            "and seed ensembling constrain complexity; the retained negative noise-control deltas "
            "show that fitting noise can still reduce performance.\n\n"
            "**Tuning recipe:** trivial and linear baselines, tiny-sample overfit "
            "checks and limited "
            "calibration precede complex models; failures remain exclusions.\n\n"
            "**Debugging:** shapes, initialization identity, independent accounting"
            " and planted-signal "
            "controls precede real data. Passing a synthetic signal control is not "
            "market evidence.\n\n"
            "**Saturation:** an early logit-space design was poorly conditioned "
            "near static vertices; "
            "the pre-freeze allocation-space amendment addressed that mechanism, while projection "
            "still creates flat regions, documented by exact vertices and Jacobian diagnostics.\n\n"
            "**Sequence models:** attention uses causal daily history; last-day and flattened "
            "baselines assess the value of temporal structure. LSTM recurrence failed its controls "
            "and is excluded. Weekly allocation data lack the abundance of high-frequency or "
            "simulated settings. These eight themes follow the supplied course document."
        ),
        md(
            "## Limitations\n\n"
            "The ETF universe, one historical realization, approximate proportional costs, weekly "
            "decisions and uncertain stationarity limit generalization. Paired bootstrap intervals "
            "measure uncertainty under the registered resampling model, not future-"
            "regime certainty; "
            "secondary and exploratory comparisons are not adjusted for multiplicity. The lambda "
            "calibration hit its lower grid boundary without extending the search. CEQ is a "
            "mean-variance approximation. Exact vertex saturation, the unmatched placebo intensity "
            "and a nontradable OOS fold-mean counterfactual further limit mechanistic claims. "
            "No universe changes, neural weekday retraining or intensity-matched "
            "null were performed. "
            "Human names and independent team verification remain pending."
        ),
        md(
            "## Conclusion\n\n"
            "The frozen experiment does not detect incremental learned-timing value over its "
            "optimized static anchor. Simpler passive references are strong on Sharpe in this "
            "historical sample. The exploratory decomposition attributes the small point increment "
            "to average allocation differences rather than favorable timing, while remaining "
            "descriptive. The evidence supports baseline discipline and cautious interpretation "
            "of complexity, rather than a claim of a profitable learned timing rule."
        ),
        md(
            "## Appendix: complete artifacts, provenance, decisions and disclosure\n\n"
            "The original tables, hashes, control evidence, full decision log and "
            "LLM-use disclosure "
            "are retained below. New documentation snapshots are separate from the original "
            "release. The complete frozen ladder, all seed vertices, all fold "
            "metrics and exposures "
            "remain available, including values not emphasized in the main text. "
            f"Observed T10 session wall time is at least "
            f"{ctx('t10/interruption_investigation/session_time_lower_bound_hours', '.6f')} hours; "
            "exact earlier stop times are unknown. Calendar span includes downtime. "
            "The raw run is not required to execute this report; reproduction "
            "instructions are in README."
        ),
        code("""
display(
    {
        k: primary[k]
        for k in [
            "protocol_hash",
            "data_hash",
            "training_source_sha",
            "completion_sha256",
        ]
    }
)
display(doc("artifacts.json"))
display(doc("posthoc/artifacts.json"))
display(doc("verification.json"))
display(pd.DataFrame(context["t10"]["interruption_investigation"]["sessions_local"]))
display(
    Markdown(
        context["t10"]["interruption_investigation"]["human_clarification_2026_11_22"]
    )
)
with pd.option_context("display.max_rows", None, "display.max_columns", None):
    for artifact in [
        "ladder.csv",
        "fold_metrics.csv",
        "seed_distribution.csv",
        "confidence_intervals.csv",
    ]:
        display(Markdown(f"### {artifact}"))
        display(table(artifact))
display(
    table("ladder.csv").query("policy in @names")[
        ["policy", "exposure_SPY", "exposure_IEF", "exposure_GLD", "exposure_SHY"]
    ]
)
display(Markdown((FINAL / "course_concepts.md").read_text(encoding="utf-8")))
display(Markdown((POST / "decisions.md").read_text(encoding="utf-8")))
disclosure = POST / "llm_use.md"
display(
    Markdown(
        (disclosure if disclosure.exists() else FINAL / "llm_use.md").read_text(
            encoding="utf-8"
        )
    )
)
display(Markdown(doc("posthoc/editorial.json")["citation"]))
"""),
    ]
    return cells, claims


def main() -> None:
    report_images()
    (POST / "decisions.md").write_text(
        (ROOT / "docs/DECISIONS.md").read_text("utf-8"), encoding="utf-8", newline="\n"
    )
    cells, claims = render_cells()
    for cell in cells:
        if cell.cell_type == "code":
            cell.source = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ruff",
                    "check",
                    "--select",
                    "I",
                    "--fix",
                    "--stdin-filename",
                    "report.py",
                    "-",
                ],
                input=cell.source,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            ).stdout
            cell.source = subprocess.run(
                [sys.executable, "-m", "ruff", "format", "--stdin-filename", "report.py", "-"],
                input=cell.source,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            ).stdout.rstrip("\n")
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    (ROOT / "notebooks/report.ipynb").write_text(
        nbformat.writes(notebook), encoding="utf-8", newline="\n"
    )
    (POST / "claims.json").write_text(
        json.dumps({"analysis_status": LABEL, "claims": claims}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        "Built artifact-only paper; original inventory preserved:",
        hashlib.sha256((FINAL / "artifacts.json").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
