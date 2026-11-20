# Registered dev calibration

Selected by mean fixed-window validation loss over seeds 0-2; no Sharpe selection.
All 72 candidate rows and seed losses are preserved in grid.csv and epochs.json.

| Model | lr | Weight decay | Epochs | Mean validation loss |
|---|---:|---:|---:|---:|
| linear | 0.01 | 0.01 | 100 | -0.0021100527241010745 |
| mlp | 0.01 | 0.01 | 1000 | -0.0018329825529213714 |
| transformer | 0.001 | 0.0001 | 1000 | -0.00175909155054104 |
| linear_flat | 0.001 | 0.0001 | 100 | -0.0020173804845892351 |

Excluded before calibration: mlp_flat, lstm.

T07's post-calibration controls must run once before T08; a failed model is excluded
under the predeclared gate without trying a runner-up.
