"""Build report inputs and notebook from existing artifacts; never fit or evaluate models."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results/final"


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text("utf-8"))


def compile_llm_use() -> None:
    """Compile the recorded model/tool contributions, retaining human disclosures verbatim."""
    log = (ROOT / "HANDOVER.md").read_text("utf-8").split("## Session log", 1)[1]
    log = re.sub(r"(?s)<!--.*?-->", "", log)
    rows = [
        "# LLM-use disclosure\n",
        "Compiled from HANDOVER.md session records. Human authors remain "
        "responsible for research claims, protocol amendments and course submission.\n",
    ]
    for block in re.split(r"(?m)^### ", log)[1:]:
        title, _, content = block.partition("\n")
        use = re.search(
            r"(?ms)^- \*\*LLM use(?: \(course declaration\))?:\*\*(.*?)(?=\n- \*\*|\n<!--|\Z)",
            content,
        )
        if use:
            rows.append("## " + title.strip() + "\n\n" + use.group(1).strip() + "\n")
    rows.append(
        "## Verification and scope\n\nNo independent human replication is implied by agent checks. "
        "Recorded tests, frozen judges and immutable provenance identify what was verified. "
        "The human supplied the course text, accepted protocol amendments and launched/stopped "
        "the production T10 sessions. No result was selected by model, seed, weekday or cost.\n"
    )
    (ROOT / "docs/LLM_USE.md").write_text("\n".join(rows), encoding="utf-8", newline="\n")


def build() -> None:
    """Snapshot documentation and render only existing final artifacts into a notebook template."""
    from aatc.config import load_protocol

    compile_llm_use()
    context = {
        "snapshot": load("data/snapshot/manifest.json"),
        "protocol": load_protocol().model_dump(mode="json", by_alias=True),
        "lambda_calibration": load("results/calibration/lambda.json"),
        "training_selected": load("results/calibration/epochs.json")["selected"],
        "controls": {task: load(f"results/controls/{task}.json") for task in ("t06", "t07", "t08")},
        "development": load("results/dev/diagnostics.json"),
        "t10": load("results/t10_manifest_summary.json"),
        "source_sha256": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "src/aatc").rglob("*.py"))
        },
    }
    for stage in ("t13-first-full", "t13"):
        if (ROOT / f"results/controls/{stage}.json").exists():
            context["controls"][stage] = load(f"results/controls/{stage}.json")
    (FINAL / "study_context.json").write_text(
        json.dumps(context, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for source, name in (
        ("docs/DECISIONS.md", "decisions.md"),
        ("docs/COURSE_CONCEPTS.md", "course_concepts.md"),
        ("docs/LLM_USE.md", "llm_use.md"),
    ):
        (FINAL / name).write_text(
            (ROOT / source).read_text("utf-8"), encoding="utf-8", newline="\n"
        )
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md("""# Adaptive AI Trading Strategy Controller

Does a Transformer add net out-of-sample value by timing allocations among fixed sleeves,
beyond an optimized static mix of those same sleeves? The primary comparisons are annualized
net ΔSharpe and ΔCEQ, Transformer **seed ensemble** minus same-fold static-optimal.
This notebook reads `results/final/` only. It does not train, calibrate or select a result.
The study is a course research exercise, not a trading recommendation."""),
        code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown, Image

ROOT = Path.cwd()
FINAL = ROOT / 'results/final'
assert FINAL.is_dir(), 'Execute from the repository root with scripts/run_report.py'
def document(name):
    return json.loads((FINAL / name).read_text(encoding='utf-8'))
def table(name):
    return pd.read_csv(FINAL / name)
primary = document('primary.json')
robustness = document('robustness.json')
context = document('study_context.json')
ladder = table('ladder.csv')
display(Markdown(f"Run `{primary['run_id']}`; {primary['periods']} holding periods; "
                 f"first execution {primary['execution_start'][:10]}, "
                 f"last exit {primary['last_exit'][:10]}."))"""),
        md("""## Data, sleeves and timing

The committed yfinance snapshot covers 2005-01-03 through 2026-11-13, with 5,502 common ETF
trading dates for SPY, IEF, GLD and SHY. Open/close prices and ex-date cash dividends construct
total returns; adjusted prices are used only in an offline cross-check. IRX is aligned using
past quotes only. A decision uses information through its close and executes at the next
trading open. The holding period ends at the following execution open; terminal incomplete
periods are excluded. Bootstrap resamples decision-known risk-free returns with the pairs.

Sleeve A selects positive relative 126-day momentum versus SHY and inverse-volatility weights,
caps each risky asset at 60%, and sends unallocated weight to SHY. Sleeve B uses inverse
volatility over SPY/IEF/GLD with capped water-filling. Sleeve C is SPY. Features are 35 causal
daily momentum, volatility, correlation, relative and prior-decision shadow features; sequences
contain 60 days. The first complete Friday sequence is 2006-04-07. Sleeves remain fixed.

Every year 2013–2026 refits a train-only normalizer and static anchor, purging training weeks
whose exits cross the prior-year boundary. Test membership is by execution year. All targets
are stitched before the shared simulator runs, retaining drift and costs across fold boundaries.
The first path trade has zero turnover; later turnover is the L1 difference from drifted weights.
Net returns use the exact multiplicative transaction-cost convention, with 5 bp primary costs."""),
        code("""display(context['snapshot'])
fraction = context['development']['a_equals_b_fraction']
display(Markdown(f"Development A=B week fraction: {fraction:.4f}. "
                 "The raw snapshot and protocol hashes appear below."))"""),
        md("""## Models, calibration and integrity

The ladder is equal weight → optimized static mix → last-day Linear → last-day MLP → Transformer.
Linear-flat is a secondary 60×35 flattened-input check. Static-optimal has three logits; learned
parameter counts are Linear 108, MLP 1,251, Transformer 12,771 and Linear-flat 6,303. Controllers
use the allocation-space residual map around their frozen same-fold anchor and Euclidean simplex
projection. Zero output heads reproduce static exactly at initialization. Training is full-batch
AdamW, CPU, float64, deterministic algorithms, one torch thread per worker, seeds 0–9.

λ=0.5 was chosen by the registered development-only volatility rule; the selected lower grid
boundary achieved 8.56% rather than the 10% target, without expanding the grid. Learning rate,
weight decay and epoch checkpoint were selected by mean development validation loss over seeds
0–2, not Sharpe. The protocol was frozen before real OOS evaluation. No OOS tuning, best-seed
selection or retraining for reporting occurred. RAM-bounded worker counts affect execution only.

MLP-flat was excluded for failing the overfit control (30/30 exact simplex vertices, all projection
Jacobian ranks zero). LSTM was excluded for failing overfit and sequence controls; it is not
promoted to primary. Linear/MLP required controls and Transformer sequence control passed. A
negative pure-noise ΔSharpe is retained as an overfitting cost, without attempting to
repair it into a positive result."""),
        code("""display(pd.DataFrame(context['training_selected']).T)
control_rows = []
for model, checks in context['controls']['t07']['metrics'].items():
    for check, finding in checks.items():
        row = {'model': model, 'control': check, 'passed': finding['passed']}
        row.update({key: value for key, value in finding.items()
                    if key not in ['name', 'deltas', 'projection_jacobian_ranks', 'passed']})
        control_rows.append(row)
display(pd.DataFrame(control_rows))
noise = []
for stage in ['t06', 't07']:
    for model in ['linear', 'lstm']:
        finding = context['controls'][stage]['metrics'][model]['noise']
        noise.append({'stage': stage, 'model': model, 'mean_delta_sharpe': finding['mean'],
                      'standard_error': finding['se'], 'one_sided_pass': finding['passed']})
display(Markdown('Retained pure-noise overfitting costs:'))
display(pd.DataFrame(noise))
display(Markdown('Excluded-model metrics are explicitly unavailable:'))
columns = ['policy', 'exclusion_reason', 'sharpe', 'ceq', 'vertex_share']
display(ladder[ladder.status == 'excluded'][columns])
timing = context['t10']['interruption_investigation']
display(pd.DataFrame(timing['sessions_local']))
display(Markdown(timing['human_clarification_2026_11_22']))
display(Markdown(f"Observed session wall time ≥{timing['session_time_lower_bound_hours']:.6f} h; "
                 "three exact stop times are unknown. Calendar span includes downtime."))"""),
        md("""## Primary results and uncertainty

Point estimates are small relative to their paired uncertainty intervals. Both intervals include
zero. Percentiles position the observed changes within the registered random-allocation null;
they are descriptive ranks, not posterior probabilities or a binary decision. The predeclared
suspicious-result guards passed. Equal weight has higher Sharpe than static-optimal, while static
has higher CEQ: training optimizes mean-variance loss rather than Sharpe. This prevents attributing
every ladder difference to increasing complexity."""),
        code("""display(Markdown(f"ΔSharpe **{primary['delta_sharpe']:+.6f}**; "
                 f"annualized ΔCEQ **{primary['delta_ceq']*100:+.4f} percentage points**. "
                 f"Placebo percentiles: {primary['placebo_percentiles'][0]:.1f}% / "
                 f"{primary['placebo_percentiles'][1]:.1f}%."))
display(pd.DataFrame(primary['primary_cis']))
names = ['ew', 'static_optimal', 'linear_ensemble', 'mlp_ensemble',
         'transformer_ensemble', 'linear_flat_ensemble']
display(ladder[ladder.policy.isin(names)][['policy','sharpe','ceq','cagr','volatility','max_drawdown','mean_turnover','vertex_share']])
display(Image(filename=str(FINAL / 'wealth.png')))
display(Image(filename=str(FINAL / 'placebo.png')))
display(table('confidence_intervals.csv'))"""),
        md("""## Predefined robustness, seeds and concentration

Costs 2 and 10 bp re-price fixed targets, with no refitting. All five weekdays are reported for
non-neural policies; only the 56 Monday–Thursday static anchors were newly fitted. Friday uses
the original outputs. Monday can have fewer decisions under the frozen holiday rule, and every
weekday retains its complete sample. No neural weekday retraining or universe extension was run.

Every individual seed appears next to its ensemble. Exact vertex shares expose concentration;
the ensemble is the allocation mean, not the best seed or a mean of seed Sharpes. Top/bottom-five
contributions are descriptive sums of paired weekly return differences; shares can exceed 100%
or reverse sign when the total is near zero. No influential week is removed."""),
        code("""display(table('cost_sensitivity.csv').query('policy in @names'))
display(table('weekdays.csv'))
display(table('seed_distribution.csv'))
display(ladder[ladder.policy.str.contains('_seed_')][['policy','sharpe','ceq','vertex_share']])
display(table('concentration.csv').query('policy in @names'))
display(table('concentration_weeks.csv').query("policy == 'transformer_ensemble'"))
display(table('fold_metrics.csv').query('policy in @names'))
display(ladder[ladder.policy.isin(names)][['policy','exposure_SPY','exposure_IEF','exposure_GLD','exposure_SHY']])
for name in names[1:]:
    display(Image(filename=str(FINAL / f'allocations_{name}.png')))"""),
        md("""## Fixed 2022 case study

This is a descriptive view of a preselected execution year, using continuous-path costs. The
Transformer ensemble's 2022 net return was −15.90%, versus −17.99% for static-optimal and −17.34%
for Linear. Transformer sleeve B is zero throughout the year: **there is no B-to-A shift** to
claim. All weekly allocations and exposures are retained. The difference is not a causal
explanation, a chosen crisis window or evidence that the model anticipated the year's shocks."""),
        code("""display(table('case2022_shifts.csv'))
display(Image(filename=str(FINAL / 'case2022_wealth.png')))
for name in ['transformer_ensemble','static_optimal','linear_ensemble']:
    display(Image(filename=str(FINAL / f'case2022_allocations_{name}.png')))
    display(Image(filename=str(FINAL / f'case2022_exposures_{name}.png')))"""),
        md("""## Course concepts 1–8

1. **Financial data:** low signal/noise, dependence, scarcity and regime changes motivate long
   walk-forward testing, costs and block inference. Weekly observations are not independent.
2. **Validation discipline:** train-only normalization, purged exits, guarded development data and
   future-poisoning tests prevent information from crossing its allowed date.
3. **Learning rates:** the registered logarithmic grid was fixed before OOS data; selected rates
   are shown above. No rate was changed in response to research results.
4. **Regularization:** AdamW decay on the residual controller, dropout, fixed-window epoch
   checkpoints and averaging ten seed allocations control complexity. The retained noise result
   quantifies an overfitting cost; regularization does not guarantee predictive value.
5. **Tuning recipe:** static/linear baselines and tiny-sample overfit checks preceded small model
   calibration. Failed optional candidates were excluded without retrying another configuration.
6. **Debugging:** shapes, exact static initialization, independent accounting judges and synthetic
   positive/negative controls preceded real evaluation. Too-good results have explicit hard stops.
7. **Saturation:** early logit-space residuals near an extreme static allocation were poorly
   conditioned. The pre-freeze allocation-space amendment and vertex/Jacobian diagnostics are
   documented; projection still creates saturated regions, exposed by exact OOS vertex shares.
8. **Sequence models:** Transformer attends to 60 daily inputs; the last-day and flattened
   baselines test whether sequence structure helps. LSTM carries a recurrent hidden state but
   failed its registered controls and remains excluded. Weekly data scarcity limits claims.

These connect directly to the supplied `docs/COURSE_CONCEPTS.md`; its exact text is retained in
the final artifacts. A passing planted-signal control does not establish a real-market signal."""),
        md("""## Limitations and reproduction

Four ETFs, one historical realization, coarse weekly targets, uncertain stationarity, snapshot
download conventions and a fixed cost approximation limit generalization. Bootstrap intervals
describe within-sample paired uncertainty under the registered resampling design, not certainty
about future regimes; secondary comparisons are not multiplicity-adjusted discoveries. CEQ is a
mean-variance utility approximation. Proportional cost sums are not terminal-wealth dollar costs.

Some learned paths spend many weeks at exact vertices. The development λ selection hit a grid
boundary, and negative noise fitting costs and excluded candidates remain findings. Optional
universe changes, feature permutation, neural weekday retraining and volatility-matched placebo
were not performed. Three human-requested T10 stops before laptop shutdown have unknown exact end
times; compute-session wall time is only a lower bound (≥9.009839 hours), not an invented total.

From an installed environment, `uv run python scripts/reproduce.py --report-only` verifies the
committed snapshot/protocol/final hashes and executes this report offline. Full frozen training
is an explicit human action: `uv run python scripts/reproduce.py --from-snapshot`; it can take
many hours, creates a new immutable run and separate analysis artifacts, and never overwrites
the committed study. See README for setup, source identity and raw-run availability.
All decisions, including every auto interpretation and superseded pre-freeze design, follow."""),
        code("""keys = ['protocol_hash','data_hash','training_source_sha','completion_sha256']
display({key: primary[key] for key in keys})
verification = FINAL / 'verification.json'
if verification.exists():
    display(document('verification.json'))
display(Markdown((FINAL / 'decisions.md').read_text(encoding='utf-8')))
display(Markdown((FINAL / 'llm_use.md').read_text(encoding='utf-8')))"""),
    ]
    for cell in cells:
        if cell.cell_type == "code":
            sorted_code = subprocess.run(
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
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=True,
            ).stdout.rstrip("\n")
            cell.source = subprocess.run(
                [sys.executable, "-m", "ruff", "format", "--stdin-filename", "report.py", "-"],
                input=sorted_code,
                text=True,
                encoding="utf-8",
                capture_output=True,
                check=True,
            ).stdout.rstrip("\n")
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    target = ROOT / "notebooks/report.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(nbformat.writes(notebook), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
