# Momentum allocation: model summary and next steps

> Historical exploration notes by Matthieu; superseded by ROADMAP.md. "L2 regularization" here is unrelated to ladder step L2.
HSG AI in Finance · Discussion draft for Egor, Matthieu and our professor

> Planning now lives in [ROADMAP.md](ROADMAP.md); frozen rules in [PROTOCOL.md](PROTOCOL.md); decisions in [DECISIONS.md](DECISIONS.md). This file stays as the exploration-phase history.

## 1. What Egor proposed

Egor proposed starting with an equal-weight ETF portfolio, learning a shared linear score from each ETF’s 4-, 12- and 26-week returns, and using softmax to turn the scores into positive portfolio weights that sum to one. Starting near equal weight gives the optimizer a diversified reference point and lets it learn how far to tilt away from it. Optimizing net certainty-equivalent return rewards returns after trading costs while penalizing volatility. Volatility features, a hidden layer and dropout were proposed extensions. We took the scoring idea into a different universe and tested the inputs in stages.

## 2. What we actually built and why

We rebalance weekly across the 49 Kenneth French value-weighted U.S. industry portfolios. We fit on 1,043 holding periods in 1996–2015, compare models on 260 in 2016–2020, and reserve 2021–2025 for final evaluation. Signals use data through the weekly signal close, and trades execute at the next trading close. The reference fee is 5 basis points (bp) per dollar bought or sold.

Annualized net certainty-equivalent return (net CE) is 52 times the mean weekly return after costs less 1.5 times its sample variance, with both terms inside the annualization. It is a risk-adjusted score. An investor’s cumulative return compounds the weekly net returns.

| Experiment | Why we tried it | What happened | What we decided and why |
| --- | --- | --- | --- |
| Equal-weight benchmark and pipeline check | Verify the timing, weights and trading costs before fitting a model. | At beta zero every score is identical, so softmax gives each industry 1/49. Weights, turnover and costs matched the benchmark, and the largest weekly net-return difference was zero. Execution and split checks passed. | Use the same calendar and accounting for every model. |
| First fitted rule, 12-week momentum | Test whether one shared coefficient could improve on equal weight. | The training fit selected beta **+0.96**. A positive beta gives more weight to industries with higher trailing returns. Validation net CE improved by **18.81 bp/year** versus equal weight. | Keep the linear rule as the starting point for the horizon comparison. |
| Momentum horizon | Compare 4, 12 and 26 weeks one at a time with the same fitting procedure. | Validation net CE differences versus equal weight were **−4.81, +18.81 and +57.70 bp/year**, respectively. | Retain 26 weeks, which led on validation. |
| Combined horizons | Test whether 12-week momentum adds information to the 26-week signal. | The joint model gained **55.78 bp/year** versus equal weight but trailed 26 weeks alone by **1.91 bp/year**, using unrounded CE. This experiment paired 26 and 12 weeks. The full three-horizon combination remains untested. | Keep the single 26-week input. A second input slightly reduced turnover but did not improve net CE. |
| Optimizer check | Verify Adam against the linear grid search before using it for the network. | Adam gave beta **0.87888874** versus **0.88** on the grid. Annualized training net CE differed by **0.000021 bp/year**. | Use the frozen linear Adam fit as the network benchmark. The agreement makes the optimizer switch an unlikely explanation for the subsequent performance gap. |
| Nonlinear scoring | Let the score change slope while keeping the same 26-week input. | The one-hidden-layer, four-ReLU network at seed 42 gained **103.67 bp/year** of validation net CE over linear Adam. Mean weekly turnover rose from **2.01% to 16.35%**. The score rose more steeply around zero and flattened near a **+32%** trailing return. | Keep the network as a candidate and check how sensitive the gain is to the fit and to trading costs. |
| Training duration | Check whether lower training loss kept translating into better validation results. | The budget was **500 updates**. Minimum training loss selected **update 369**, which delivered **11.6942%** validation net CE. Both curves improved early. From roughly updates 133 to 170, training CE edged up while validation CE fell about **2.4 bp/year**, then both were nearly flat. | Keep the training-only checkpoint rule. Update 133 was a retrospective validation diagnostic. Choosing it would use validation to select the checkpoint. |
| Random seeds | Check sensitivity to initialization. | Seeds **0, 1, 2, 3 and 42** all beat linear Adam on the same validation history. The median gain was **83.71 bp/year**, with a range of **78.08–105.72**. All learned a steep positive tilt near zero. Two curves plateaued near +32%, and three declined after peaking near that level. | Treat the steep tilt as recurring across initializations. These runs share one market history. |
| Learning rate | Compare Adam rates with the same initialization within each seed. | At **0.001, 0.01 and 0.03**, median validation gains over linear Adam were **−21.51, +83.71 and +84.23 bp/year**. At 0.001, training loss was still falling at the budget limit. At 0.03, loss oscillated more, and only one seed beat its own 0.01 result. The median paired difference was **−2.10 bp/year**. | Keep **0.01**. The paired comparisons were more informative than the slightly higher unpaired median at 0.03. |
| Hidden-layer width | Check whether more or fewer units help at 0.01 with seed 42 fixed. | Both units in the **2-unit** fit started inactive, leaving it at equal weight and **10.0814%** net CE. The **4-unit** fit reached **11.6942%**. The **8-unit** fit traded **20.29%** per week and reached **11.4634%**, trailing four units by **23.08 bp/year**. | Keep four units as the working width. With one seed, the ranking is preliminary. |
| Independent audit and transaction costs | Verify the backtest and measure how much the higher turnover costs. | The rebuild matched all 260 weeks, with a maximum network weekly net-return difference of **6.66e−16**. At **0, 5, 10 and 15 bp** per dollar traded, the network led linear Adam by **141.06, 103.67, 66.28 and 28.88 bp/year**, respectively, using frozen trades. Omitting 2020 reversed the 5 bp difference to **−47.41 bp/year**. | The advantage survived the tested fees on the full validation sample, but it shrank substantially as fees rose and depended heavily on 2020. The saved fee grid covers linear Adam and the network. Equal weight was verified at 5 bp. |

## 3. What the results support

The working configuration is one unscaled 26-week momentum input, four ReLU units in one hidden layer, Adam at 0.01, a 500-update budget and checkpoint selection by minimum training loss. At the reference fee, the seed-42 network’s **11.6942%** annualized net CE compares with **10.6575%** for linear Adam and **10.0814%** for equal weight. Its gains were **103.67 bp/year over linear Adam** and **161.28 bp/year over equal weight**. The **83.71 bp/year** figure is the five-seed median against linear Adam.

The network had both a higher annualized mean net return (**17.25% vs. 16.63%**) and lower annualized volatility (**19.25% vs. 19.96%**) than linear Adam. Those differences contributed **61.93** and **41.74 bp/year**, respectively, to the net CE edge. The compounded net returns over validation were **115.54%** and **107.64%**, respectively.

The independent audit rebuilt equal weight, linear Adam and the reconstructed seed-42 checkpoint from daily returns at the reference fee. The other lookback, seed, learning-rate and width comparisons are supported by the saved notebook outputs. The network changed both the strength of the momentum tilt and the shape of the score, so their separate contributions remain unknown. Costs and initialization affect the size of the gain, and its persistence on new market dates remains untested.

## 4. What is still worth trying

- **Complete the cost comparison.** Add equal weight at 0, 10 and 15 bp per dollar traded using its existing trades. Use the verified 5 bp result alongside the completed linear and network fee grid. Higher fees matter because the network trades roughly eight times as much as linear Adam.
- **Test L2 regularization.** The current L2 penalty is zero. Keep the input, architecture, learning rate, 500-update budget, training-loss checkpoint rule and initial seed 42 fixed. Penalize the sum of squared layer weights, excluding biases. Set three strengths so the penalty evaluated at the unregularized checkpoint is approximately `0.000001`, `0.00001` and `0.0001` in weekly loss units, alongside the zero-penalty reference. The reference weekly loss is about `−0.00124`, so these levels range from small to material. Select checkpoints on the training objective and compare validation portfolios using financial net CE before the L2 penalty. Test whether the penalty reduces turnover and whether any reduction improves net CE at higher fees.

Freeze the final specification and evaluation rules before the one-time 2021–2025 test.

Run the final test
