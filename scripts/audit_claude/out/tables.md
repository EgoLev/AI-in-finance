### T-A1 QLIKE and log-MSE vs the same realized 5-day target (20 datasets, 995 test windows each)
| Forecaster | mean QLIKE | SE | mean log-MSE | SE |
|---|---:|---:|---:|---:|
| Oracle (true conditional variance) | 0.2751 | 0.0050 | 0.6867 | 0.0136 |
| EWMA 0.94 | 0.3014 | 0.0064 | 0.7143 | 0.0158 |
| HAR-RV (1/5/22 OLS, fit on training only) | 0.2855 | 0.0058 | 0.7082 | 0.0125 |
| LSTM, registered recipe (5 epochs) | 7.8080 | 0.0249 | 78.3311 | 0.4329 |

### T-A2 forecast / realized-target ratio, pooled over 20 x 995 windows
| Forecaster | p05 | p25 | median | p75 | p95 |
|---|---:|---:|---:|---:|---:|
| oracle | 0.403 | 0.763 | 1.231 | 2.083 | 5.2 |
| ewma | 0.363 | 0.709 | 1.178 | 2.051 | 5.1 |
| har | 0.389 | 0.763 | 1.240 | 2.125 | 5.2 |
| lstm5 | 1693.235 | 3759.665 | 6484.223 | 11441.750 | 29123.2 |

### T-A3 headline statistic (EWMA minus LSTM QLIKE)
Independent: -7.506611 (SE 0.026249); repo handler re-run on CPU: -7.506611 (SE 0.026249); stored CUDA run: -7.506611 (SE 0.026249).

### T-A4 diagnostic budgets (NOT retries; all 20 datasets; improvement = QLIKE(EWMA)-QLIKE(LSTM))
| Variant | mean improvement | SE | LSTM QLIKE | LSTM log-MSE | mean of per-dataset median(f/y) |
|---|---:|---:|---:|---:|---:|
| registered: 5 epochs (10 steps) | -7.5066 | 0.0262 | 7.8080 | 78.3311 | 6484 (pooled median) |
| ep20 | -6.4343 | 0.0190 | 6.7357 | 60.4888 | 2173.278 |
| ep100 | -0.1397 | 0.0216 | 0.4411 | 0.7296 | 0.876 |
| ep300 | -0.0407 | 0.0068 | 0.3421 | 0.6599 | 0.959 |
| ep1000 | -0.1972 | 0.0209 | 0.4986 | 0.9015 | 0.968 |
| bias_init_ep5 | -0.1223 | 0.0195 | 0.4237 | 0.7251 | 0.911 |
| bias_init_ep20 | -0.0243 | 0.0048 | 0.3257 | 0.6292 | 0.935 |

Headroom: EWMA - oracle QLIKE = 0.0263 (SE 0.0026); EWMA - HAR = 0.0159 (SE 0.0028).

### T-A5 LSTM losses per epoch, dataset 2000, registered recipe (483 windows = 2 batches/epoch)
| epoch | optimizer steps | train MSE(log var) | test MSE(log var) | test QLIKE | mean predicted log-var |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 79.541 | 78.692 | 7.830 | 0.033 |
| 2 | 4 | 79.138 | 78.287 | 7.807 | 0.010 |
| 3 | 6 | 78.729 | 77.873 | 7.784 | -0.013 |
| 4 | 8 | 78.310 | 77.447 | 7.760 | -0.037 |
| 5 | 10 | 77.878 | 77.004 | 7.735 | -0.063 |

Same dataset, same code, longer (diagnostic):
| epoch | steps | train MSE | test MSE | test QLIKE | mean pred log-var |
|---:|---:|---:|---:|---:|---:|
| 10 | 20 | 75.302 | 74.289 | 7.579 | -0.218 |
| 20 | 40 | 61.093 | 58.273 | 6.591 | -1.206 |
| 30 | 60 | 37.458 | 35.213 | 4.878 | -2.922 |
| 50 | 100 | 13.920 | 12.985 | 2.543 | -5.295 |
| 80 | 160 | 1.985 | 1.648 | 0.484 | -7.836 |
| 100 | 200 | 0.772 | 0.675 | 0.344 | -8.840 |
| 150 | 300 | 0.638 | 0.608 | 0.305 | -8.811 |
| 200 | 400 | 0.633 | 0.613 | 0.310 | -8.811 |
| 300 | 600 | 0.617 | 0.623 | 0.317 | -8.808 |

Target: mean train log-target -8.816; mean realized 5-day target 2.07e-04.

### T-A6 real dev data (<= 2012-12-31) with the saved calibration checkpoints; validation 2011-2012, SPY/IEF/GLD, 497 days each
| model | QLIKE equal-asset | SPY | IEF | GLD | median f/y SPY | IEF | GLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| lstm5 | 0.3986 | 0.363 | 0.334 | 0.499 | 1.04 | 1.82 | 1.18 |
| lstm10 | 0.4429 | 0.436 | 0.322 | 0.571 | 0.87 | 1.75 | 0.98 |
| lstm20 | 0.4163 | 0.376 | 0.301 | 0.572 | 0.91 | 1.63 | 1.09 |
| ewma | 0.3852 | 0.442 | 0.280 | 0.433 | 1.15 | 1.30 | 1.41 |
| har | 0.3678 | 0.398 | 0.280 | 0.426 | 1.48 | 1.42 | 1.63 |
| const | 1.0391 | 1.322 | 0.718 | 1.077 | 0.70 | 3.81 | 0.70 |

Training windows 49904, steps/epoch 195, mean log-target -8.236.

### T-B1 generator checks (500 independent daily-sum datasets unless noted)
- quote_is_holding_week_sigma: True
- independent_equals_repo: True
- empirical_stay_prob: 0.9006618181818182
- share_high_state: 0.49815942028985505
- mean_weekly_return_low_state: 0.0009839747513964339
- mean_weekly_return_high_state: 0.0008915111818295629
- sd_weekly_return_low_state: 0.004005406120145204
- sd_weekly_return_high_state: 0.08022470254974146
- return_on_lag_return: {'slope': -0.0005918226766889437, 't': -0.38007915053665353}
- return_on_holding_week_sigma: {'slope': -0.00130342022488104, 't': -0.5611108923245254}
- return_on_prev_week_sigma: {'slope': -0.0029879882411083807, 't': -1.2863049905193533}
- corr_sq_return_with_holding_sigma_sq: 0.4385170941999615
- corr_abs_return_with_holding_sigma: 0.6619899082918164
- lag1_autocorr_abs_return: 0.5590744692824658
- R2_sq_return_on_sigma_sq: 0.1922972419055779
- HAR_vs_holding_sigma_corr_mean_over_20_test_sets: 0.6696184568614473
- HAR_mean_forecast_high_vs_low_state: [0.06666881441254423, 0.04436397324628015]

### T-B2 oracle A1b policy (cash fraction rule c_low/c_high by true holding-week state; risky split equally)
Registered 20 datasets, 96 test weeks. MC = 1000 fresh groups of 20 datasets.
| lambda | rule | (c_low,c_high) | mean dCEQ (reg-20) | SE | mean/SE | passes >2SE | MC E[d] | MC SD/dataset | MC P(pass) |
|---:|---|---|---:|---:|---:|:--:|---:|---:|---:|
| 0.5 | loss-optimal (pop., 1500 datasets) | (0.0, 0.38) | 0.0015 | 0.0056 | 0.26 | no | 0.0059 | 0.0226 | 0.224 |
| 0.5 | hindsight on the 20 test sets | (0.0, 0.0) | 0.0068 | 0.0108 | 0.63 | no | -0.0005 | 0.0434 | 0.028 |
| 0.5 | selected on 20 training periods | (0.0, 0.22) | 0.0049 | 0.0015 | 3.32 | yes | 0.0042 | 0.0060 | 0.853 |
| 0.5 | state-blind constant cash | (0.04, 0.04) | 0.0060 | 0.0091 | 0.66 | no | -0.0002 | 0.0365 | 0.030 |
| 1.0 | loss-optimal (pop., 1500 datasets) | (0.0, 0.7) | 0.0050 | 0.0192 | 0.26 | no | 0.0182 | 0.0778 | 0.177 |
| 1.0 | hindsight on the 20 test sets | (0.0, 0.48) | 0.0079 | 0.0097 | 0.82 | no | 0.0143 | 0.0398 | 0.363 |
| 1.0 | selected on 20 training periods | (0.0, 0.6) | 0.0071 | 0.0149 | 0.48 | no | 0.0171 | 0.0605 | 0.250 |
| 1.0 | state-blind constant cash | (0.52, 0.52) | -0.0011 | 0.0116 | -0.10 | no | 0.0060 | 0.0470 | 0.084 |
| 2.0 | loss-optimal (pop., 1500 datasets) | (0.0, 0.84) | 0.0346 | 0.0247 | 1.40 | no | 0.0478 | 0.1027 | 0.550 |
| 2.0 | hindsight on the 20 test sets | (0.0, 0.74) | 0.0358 | 0.0204 | 1.75 | no | 0.0459 | 0.0855 | 0.664 |
| 2.0 | selected on 20 training periods | (0.0, 0.8) | 0.0354 | 0.0230 | 1.54 | no | 0.0473 | 0.0958 | 0.596 |
| 2.0 | state-blind constant cash | (0.76, 0.76) | 0.0228 | 0.0216 | 1.05 | no | 0.0328 | 0.0899 | 0.370 |
| 5.0 | loss-optimal (pop., 1500 datasets) | (0.0, 0.94) | 0.1390 | 0.0283 | 4.91 | yes | 0.1408 | 0.1276 | 0.998 |
| 5.0 | hindsight on the 20 test sets | (0.0, 0.9) | 0.1396 | 0.0267 | 5.23 | yes | 0.1401 | 0.1211 | 0.999 |
| 5.0 | selected on 20 training periods | (0.0, 0.92) | 0.1394 | 0.0275 | 5.07 | yes | 0.1406 | 0.1243 | 0.999 |
| 5.0 | state-blind constant cash | (0.9, 0.9) | 0.1246 | 0.0275 | 4.54 | yes | 0.1245 | 0.1233 | 0.996 |

### T-B3 power map, lambda 0.5 (c_low = 0 row; 1000 groups x 20 datasets)
| c_high | E[d] | SD/dataset | P(mean > 2SE) |
|---:|---:|---:|---:|
| 0.0 | -0.0003 | 0.0431 | 0.035 |
| 0.1 | 0.0021 | 0.0260 | 0.062 |
| 0.2 | 0.0039 | 0.0091 | 0.484 |
| 0.3 | 0.0051 | 0.0090 | 0.714 |
| 0.4 | 0.0058 | 0.0259 | 0.174 |
| 0.5 | 0.0060 | 0.0430 | 0.095 |
| 0.6 | 0.0056 | 0.0602 | 0.067 |
| 0.7 | 0.0046 | 0.0774 | 0.054 |
| 0.8 | 0.0031 | 0.0946 | 0.044 |
| 0.9 | 0.0011 | 0.1118 | 0.032 |
| 1.0 | -0.0015 | 0.1291 | 0.027 |

Best-power rule by lambda (grid step 0.1): lambda 0.5: (0.0,0.3) E=0.0051 SD=0.0090 P=0.714; lambda 1.0: (0.0,0.3) E=0.0071 SD=0.0089 P=0.938; lambda 2.0: (0.0,0.3) E=0.0111 SD=0.0089 P=1.000; lambda 5.0: (0.0,0.3) E=0.0231 SD=0.0102 P=1.000

### T-B4 learned Linear controllers on the same 20 datasets (refits with repo fit_policy; diagnostics)
| variant | mean dCEQ | SE | mean/SE | SD/dataset |
|---|---:|---:|---:|---:|
| repo_A1a | 0.0181 | 0.0248 | 0.73 | 0.1111 |
| repo_A1b | 0.0329 | 0.0390 | 0.84 | 0.1743 |
| zscore_all_A1b | -0.0022 | 0.0374 | -0.06 | 0.1671 |
| risk_only_zscore_A1b | 0.0389 | 0.0396 | 0.98 | 0.1771 |
| vix_only_zscore_A1b | 0.0187 | 0.0423 | 0.44 | 0.1892 |
| risk_only_raw_A1b | 0.0206 | 0.0498 | 0.41 | 0.2226 |

Independent replay of the stored allocations: A1a: mean 0.018073, SE 0.024846, max|diff vs stored| 8.3e-17; A1b: mean 0.032876, SE 0.038974, max|diff vs stored| 5.6e-17

### T-B5 what the stored A1b allocations do (test weeks, by true state)
| seed | mean cash, low-vol weeks | mean cash, high-vol weeks | corr(cash, high-vol) | mean max single-asset weight | weeks with max weight > 0.99 |
|---:|---:|---:|---:|---:|---:|
| 1000 | 0.091 | 0.000 | -0.96 | 0.60 | 0 |
| 1001 | 0.103 | 0.000 | -0.99 | 0.82 | 68 |
| 1002 | 0.046 | 0.000 | -0.98 | 0.62 | 0 |
| 1003 | 0.123 | 0.266 | 0.56 | 0.50 | 0 |
| 1004 | 0.047 | 0.000 | -0.96 | 0.55 | 0 |
| 1005 | 0.106 | 0.000 | -0.97 | 0.59 | 0 |
| 1006 | 0.081 | 0.000 | -0.87 | 0.70 | 0 |
| 1007 | 0.127 | 0.000 | -0.98 | 0.73 | 50 |
| 1008 | 0.126 | 0.488 | 0.80 | 0.48 | 0 |
| 1009 | 0.107 | 0.226 | 0.58 | 0.58 | 0 |
| 1010 | 0.112 | 0.000 | -0.99 | 0.65 | 0 |
| 1011 | 0.091 | 0.000 | -0.96 | 0.58 | 0 |
| 1012 | 0.149 | 0.569 | 0.78 | 0.46 | 0 |
| 1013 | 0.061 | 0.000 | -0.97 | 0.64 | 0 |
| 1014 | 0.066 | 0.000 | -0.94 | 0.70 | 0 |
| 1015 | 0.150 | 0.397 | 0.44 | 0.58 | 0 |
| 1016 | 0.144 | 0.430 | 0.68 | 0.50 | 0 |
| 1017 | 0.095 | 0.000 | -0.94 | 0.59 | 0 |
| 1018 | 0.105 | 0.000 | -0.94 | 0.59 | 0 |
| 1019 | 0.069 | 0.000 | -0.96 | 0.68 | 0 |