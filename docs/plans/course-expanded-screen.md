# Expanded allocation screen

This is a new development screen. Its 2011 and 2012 validation folds have
been examined before. The 2010 fold is added to the same expanding-year
design. No fold uses an outcome past its calendar year-end, and no
historical test results enter screening or confirmation. The historical
2013–2026 path has already been examined and is exploratory.

The matched reference is the existing smaller Transformer around the
fold-fitted static anchor. Compare each alternative independently.

| Candidate | Intervention |
| --- | --- |
| Restricted static | Residual scale 0.5 instead of 1.0 |
| Restricted equal | Same scale 0.5 with equal sleeve weights as anchor. Compare also with restricted static to isolate the anchor change. |
| Negative Sharpe | Minimize annualized negative Sharpe of simulated net excess returns using decision-known IRX |
| Turnover penalty | Add 0.0001 times mean asset turnover to training loss and retain actual 5 bp transaction costs |
| Reduced features | Keep each asset's 63- and 126-day momentum and 63-day volatility. Keep all 60 time steps. |
| Ridge | Fit a unit-penalty ridge to relative gross sleeve returns using the 12 last-day inputs and map forecasts around the same static anchor |
| Forecast then allocate | Replace ridge with unpenalized least squares on the same targets and inputs. Use the same forecast-to-allocation rule. |
| CNN | Replace attention with one causal convolution over the 60 by 35 observed inputs. Use eight filters, kernel width five, dilation two, ReLU, temporal mean pooling, dropout 0.1 and a zero-initialized linear head. |

Ridge and least squares use centered training inputs and targets with an
unpenalized intercept. Divide forecasts by one percentage point before the
residual softmax and the same simplex projection. All models use the same
net simulator and evaluation dates.

## Development and promotion

Run seed 0 only and cap neural fits at 80 epochs. Choose checkpoints by
exact-cost net validation Sharpe for all neural fits, including the
reference. Count epoch zero, use patience 50 and restore the best state.
This is a common checkpoint rule for the new screen. Earlier development
fits used mean–variance checkpoints and are preserved as earlier studies.
Use two CPU threads, one fit at a time, at most 64 windows per encoder chunk,
and resume checkpoints saved every ten epochs. Time the first ten updates
on the 2011 fold for each neural architecture or objective. Continue from
the same checkpoint to the screening cap. Ridge and least squares are
deterministic and have no epochs.

For each calendar fold report net Sharpe, annualized net mean–variance
objective, mean asset turnover, and allocation instability. Instability is
the mean weekly sum of absolute changes in sleeve weights. Smaller values
are more stable. Compare candidates to the matched reference on each fold
and average the differences with equal fold weights.

A candidate must increase average turnover by at most five percentage
points and instability by at most ten percentage points. Then it must pass
one of the following routes.

- **Sharpe.** Mean Sharpe increases by at least 0.10 and improves in at least
  two folds. The average weekly mean–variance loss may worsen by up to 2 bp.
- **Mean–variance.** Mean weekly loss improves by at least 1 bp and improves
  in at least two folds. Mean Sharpe may fall by up to 0.05.
- **Turnover.** Mean asset turnover drops by at least two percentage points
  and drops in at least two folds. Instability does not increase. Mean
  Sharpe may fall by up to 0.05 and mean weekly loss worsen by up to 1 bp.

Promote at most one candidate. Rank passing candidates by their largest
qualifying improvement divided by its route threshold. Ties follow table order.
Confirm the winner and matched reference on seeds 1 and 2, reusing seed 0.
Apply the same gates to the per-fold seed means. Reuse deterministic models.
If the candidate fails confirmation, stop. If it passes, freeze each neural
model's per-seed median checkpoint epoch across the three folds before
running 14 annual walk-forward folds. Annual refits use those horizons and
train-only inputs and outcomes. Evaluate both methods once on the same
stitched historical path. Reuse matching benchmark allocations and declare
the historical comparison exploratory.

The threshold and allocation-stability definition were fixed before the new
screen. Because earlier results on two development folds were known, the
expanded screen is further development evidence.
