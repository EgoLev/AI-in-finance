# Expanded allocation screen results

The [predefined plan](plans/course-expanded-screen.md) added a 2010 development
fold to the previously examined 2011 and 2012 folds. The three folds have
194, 246 and 298 training weeks and 50, 50 and 51 validation weeks. The
last validation trade exits on 31 December 2012. Each neural checkpoint uses
the same exact-cost net validation Sharpe criterion. Promotion allows
prespecified Sharpe, mean–variance or turnover improvements. Allocation
instability is the mean weekly sum of absolute changes in sleeve weights.

## One-seed screen

All metrics are unweighted averages across the three validation folds.
Mean–variance is annualized at 52 weeks. Turnover is measured in asset
weights. Instability is measured in sleeve weights.

| Policy | Net Sharpe | Annualized mean–variance | Weekly turnover | Weekly instability | Fit and scoring time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched Transformer reference | 1.451 | 10.58% | 12.62% | 7.76% | 25.3 s |
| Restricted static anchor | 1.427 | 10.05% | 11.19% | 5.00% | 25.5 s |
| Restricted equal-weight anchor | 1.180 | 9.10% | 5.81% | 1.10% | 20.6 s |
| Negative net Sharpe training | 1.562 | 11.21% | 13.40% | 10.17% | 25.2 s |
| Extra turnover penalty | 1.447 | 10.57% | 12.56% | 7.77% | 25.1 s |
| Reduced features | 1.395 | 9.09% | 6.87% | 3.81% | 25.0 s |
| Ridge with forecast allocation | 1.279 | 8.56% | 10.38% | 1.65% | ~0.005 s |
| Ordinary least squares with forecast allocation | 1.226 | 9.85% | 11.09% | 7.60% | ~0.005 s |
| Small temporal CNN | 1.312 | 8.69% | 9.77% | 2.57% | 7.2 s |

The 1,435-parameter CNN's first ten epochs took 0.31 seconds against 1.11
for the matched Transformer on the 2011 fold. Its 60-session input window
and cheaper causal convolution made it practical to include. The
12-feature Transformer retained 60 time steps and had similar runtime to
the reference. Each timed fit resumed from its ten-epoch checkpoint.

Switching the equally restricted controller from the fitted static
anchor to equal sleeves reduced turnover by another 5.38 percentage
points and instability by 3.90 points. Its mean Sharpe decreased by
0.248 and its annualized mean–variance objective decreased by 0.95
percentage points versus the static-anchored restriction. Ridge was
steadier than least squares in this forecast-to-allocation design. The
small additional turnover penalty had very little effect at the chosen
magnitude.

Only negative-Sharpe training passed the initial screen, through both the
Sharpe and mean–variance routes. The exploratory historical path remained
outside this assessment.

[Per-fold screening results and benchmark timings](../course/regularisation/expanded_results/screening.json)

## Three-seed confirmation

Only the matched reference and the negative-Sharpe candidate ran with
seeds 1 and 2. Seed 0 was reused. The table reports candidate minus
reference, using within-fold means over the three seeds.

| Development fold | Net Sharpe | Weekly mean–variance | Asset turnover | Sleeve instability |
| --- | ---: | ---: | ---: | ---: |
| 2010 | +0.009 | −0.41 bp | −0.56 pp | −0.48 pp |
| 2011 | +0.033 | −1.72 bp | +0.25 pp | +0.35 pp |
| 2012 | +0.131 | +2.63 bp | +1.49 pp | +6.54 pp |
| Equal-fold average | **+0.058** | **+0.17 bp** | **+0.39 pp** | **+2.14 pp** |

The three-seed mean Sharpe gain was below the predefined +0.10 threshold.
Both economic quantities improved on average, by amounts below their
promotion thresholds. The weekly mean–variance improvement of 0.17 bp
is about 0.09 percentage points annualized. The turnover route also
failed. The annual entry point rejected this confirmation before loading
the historical data. There are no new historical refits or test results
for these candidates.

The one-seed screen took 154 seconds of fit and scoring time. Confirmation
took another 101 seconds. Fold preparation time is additional. The study
ran sequentially with two CPU threads, 64-window chunks, validation
patience of 50 and ten-epoch checkpoints. Every completed candidate will
be reused when rerun in the same output directory.

Run the following from the repository root.

```bash
uv run python course/regularisation/course_expanded.py
uv run python course/regularisation/course_expanded.py --confirm
```

[Three-seed confirmation](../course/regularisation/expanded_results/confirmation.json) ·
[All fold and seed metrics](../course/regularisation/expanded_results/fold_metrics.csv)
