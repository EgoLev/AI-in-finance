# Historical presentation research log

Preserved from the separate presentation export. Machine-specific paths in the old execution notes have been redacted. See [the archive note](README.md) for the validation-boundary limitation.


### 2026-11-24 · Weekly timing and the training objective · Codex / GPT-6

- **Question:** Did changing strategy weights each week improve the annualized return–variance objective for either fitted model?
- **Plan before execution:** Compare each Section 9 dynamic path with its own annual fixed-average benchmark, whose strategy weights are averaged over training and held fixed for the following evaluation year. Use weekly net returns and the notebook's 52-week annualization and risk penalty with sample variance (). Score each portfolio separately before subtracting fixed from dynamic. Reuse Section 10's paired circular block draws and report the 2.5th and 97.5th percentiles of the difference. Verify the week alignment, unrounded Section 9 objectives and previously saved Sharpe comparisons.
- **Decisions:** This is a retrospective diagnostic conditional on the fitted models. The presentation notebook governs its settings. Consulted the research repository's AGENTS.md, HANDOVER.md, TASKS.md, PROTOCOL.md, TEST_PLAN.md and DECISIONS.md from the local final archive. That archive documents a separate frozen experiment and has its own handover. The presentation export has no session log, so this log follows the group’s dated handover format.
- **LLM use (course declaration):** Codex / GPT-6 session 01a20e90-eb52-71f3-a192-0f2e765dc433 planned the comparison.

- **Done:** Added the method, one analysis cell and the interpretation after the paired Sharpe bootstrap in Section 10. Saved the notebook outputs from a fresh Python 3.12.16 kernel. Added the interpretation after the run and checked that all executed code and saved outputs were retained.
- **Files changed:** `02_allocation_project.ipynb`, `requirements-course.txt` and `docs/RESEARCH_LOG.md`.
- **Verification:** From the staged project directory, ran the following command. The temporary runner opened a fresh `python3` kernel via `nbclient`, executed every cell, checked the displayed Section 9 and Sharpe tables against the original export, then saved the outputs. The notebook also runs via Jupyter's Restart Kernel and Run All Cells with the dependencies in `requirements-course.txt`.

  ```bash
  JUPYTER_PATH=../venv/share/jupyter JUPYTER_RUNTIME_DIR=../runtime IPYTHONDIR=../ipython MPLCONFIGDIR=../mplconfig ../venv/bin/python ../verify_allocation.py
  ```

- **Verified results:** Both portfolios in each pair use the same 722 evaluation weeks, with execution dates from 2013-01-07 through 2026-11-02. The path order matches the archived execution calendar. The dynamic scores matched the same run's unrounded Section 9 values exactly: `0.08083372475779374` for Linear and `0.08289311975638333` for Neural network. The rerun reproduced the archived Section 9 summary and all four Section 10 Sharpe differences and intervals at their saved precision. The notebook reused the existing 3,000 circular eight-week block draws (seed 26), the 5 bp trading cost and the 0.5 risk penalty.

  | Model | Dynamic objective | Fixed-average objective | Difference (pp) | 95% paired interval (pp) |
  |---|---:|---:|---:|---:|
  | Linear | 8.08% | 8.57% | −0.49 | [−1.56, +0.57] |
  | Neural network | 8.29% | 8.71% | −0.42 | [−1.52, +0.70] |

  | Portfolio | Reference | Sharpe difference | 95% paired interval |
  |---|---|---:|---:|
  | Linear | Fitted fixed mix | +0.082 | [−0.135, +0.303] |
  | Neural network | Linear | −0.011 | [−0.102, +0.075] |
  | Linear | Linear fixed average | −0.077 | [−0.193, +0.039] |
  | Neural network | Neural network fixed average | −0.078 | [−0.203, +0.053] |

- **Interpretation:** Weekly weighting lowered the observed objective and Sharpe for both models relative to their own fixed-average portfolios. Both objective intervals include zero and allow for losses or gains. This is a retrospective diagnostic conditional on the fitted models.
- **Problems and deviations:** The configured checkout `EgoLev/AI-in-finance` was absent and accessing GitHub required authentication. Used the local presentation export, verified byte for byte against the presentation-ready archive. The sandbox initially blocked the local Jupyter socket bind with `PermissionError: [Errno 1] Operation not permitted`. The first approved execution reached the pre-existing `autograd.scipy.special` import and failed with `ModuleNotFoundError: No module named 'scipy'`. Added the missing `scipy==1.17.1` runtime pin and successfully reran. The models, snapshot, portfolio costs and bootstrap settings came from the original notebook.
- **LLM use (course declaration):** This Codex / GPT-6 session added the diagnostic and interpretation, resolved the dependency issue, ran the notebook, and verified the week alignment, unrounded objectives and archived Sharpe output.

### 2026-11-24 · Accounting for the weekly timing gap · Codex / GPT-6

- **Question:** How much of each model's historical Section 10 timing gap came from gross return, realized trading costs and the net-return variance penalty?
- **Plan before execution:** Use each model's Section 9 dynamic and fixed-average gross and net paths on the same 722 evaluation weeks. Compute dynamic minus fixed for the mean of weekly gross return, the mean of each path's weekly net return minus gross return, and the sample variance of weekly net return (`ddof=1`). Annualize with 52 and multiply the variance difference by the negative notebook risk penalty. Verify that the three contributions sum to each model's existing unrounded Section 10 difference before multiplying by 100 for the presentation table. Identify the component that contributed most to each historical gap.
- **Notebook copy:** The shared checkout at `EgoLev/AI-in-finance` is absent, and the Downloads presentation export contains the verified comparison and its research log. This entry was recorded in a staged copy of that export before execution.
- **LLM use (course declaration):** Codex / GPT-6 session 01a20e90-eb52-71f3-a192-0f2e765dc433 planned the accounting breakdown.

- **Done:** Added the accounting method, one analysis cell and a short interpretation immediately after the Section 10 objective comparison. Saved the clean-kernel outputs and added the interpretation afterward with the executed code and outputs intact.
- **Files changed:** `02_allocation_project.ipynb` and `docs/RESEARCH_LOG.md` in the Downloads presentation export. The existing research log entries were preserved.
- **Verification:** Ran all cells in a fresh Python 3.12.16 Jupyter kernel via `nbclient`. The command below ran from the staged project directory using the existing course environment. The previous Section 9 table, Section 10 Sharpe table and Section 10 objective table reproduced exactly as saved. Both paths used the same 722 ordered evaluation weeks, and the execution dates matched the archived calendar. The component sums matched the prior unrounded dynamic-minus-fixed objective differences of `-0.0048613095815200486` and `-0.004160936769628698` in decimal return units. Sum-minus-objective residuals were `5.20e-18` and `2.95e-17`, respectively.

  ```bash
  JUPYTER_PATH=<legacy-local-path> JUPYTER_RUNTIME_DIR=../runtime IPYTHONDIR=../ipython MPLCONFIGDIR=../mplconfig <legacy-local-path> ../verify_accounting.py
  ```

- **Verified results:** All figures are annualized percentage points, dynamic minus fixed average. Totals use unrounded contributions.

  | Model | Gross return | Trading costs | Risk penalty | Objective difference |
  |---|---:|---:|---:|---:|
  | Linear | −0.3489 | −0.1035 | −0.0338 | −0.4861 |
  | Neural network | −0.2851 | −0.0777 | −0.0533 | −0.4161 |

- **Interpretation:** Lower gross returns contributed most to both gaps. Higher realized trading costs contributed the next largest amount, followed by the penalty for higher weekly net-return variance. This is an accounting breakdown of the 722 historical weeks conditional on the fitted models.
- **Problems and deviations:** The sandbox blocked the initial local Jupyter IPC bind with `zmq.error.ZMQError: Operation not permitted`. The approved rerun succeeded. The models, data, requirements, costs, risk penalty and prior bootstrap settings were reused. The shared checkout was unavailable, so the changes are in the presentation export only.
- **LLM use (course declaration):** This Codex / GPT-6 session added the breakdown, executed and saved the notebook, and reconciled the contributions to the previous raw objective differences.

### 2026-11-24 · Direct net-Sharpe training · Codex / GPT-6

- **Question and hypothesis:** Does fitting the existing four-unit network directly on negative annualized Sharpe of weekly net excess returns improve historical evaluation Sharpe? The directional hypothesis is that the Sharpe-trained network improves on equal weights (primary) and on the original return–variance-trained network (secondary).
- **Plan before execution:** Keep the five features, four tanh units, softmax output, seed-26 initialization, full-batch Adam at 0.02, decision dates, input-window embargo, annual refits, simulator and 5 bp trading costs. Subtract the decision-date IRX-based holding-period risk-free return in both training and validation. Confirm that the differentiable net paths and their Sharpe match the evaluation simulator when run on the same weights and dates. Score the original 10, 30 and 60 step budgets by annualized Sharpe on the existing 2011–2012 validation block, choosing the highest score and the smallest budget in an exact tie. Evaluate only the selected budget once on the stitched 722-week path. Report the original network, Sharpe-trained network, equal weights and fitted fixed mix. Reuse the existing 3,000 paired circular eight-week block draws for new minus equal weights and new minus original Sharpe. Stop after these comparisons regardless of the result.
- **Prior work and scope:** The presentation log and local research archives contain no matching experiment. The archived frozen study discusses direct Sharpe as a design alternative and uses a different model-selection plan. This follow-up is exploratory and uses the existing presentation export. The shared checkout is unavailable.
- **LLM use (course declaration):** Codex / GPT-6 session 01a20e90-eb52-71f3-a192-0f2e765dc433 planned the exploratory experiment.

- **Done:** Added and executed the exploratory Section 12. Reused the original differentiable trading calculation and optimizer for both losses. Reused the decision-date holding-period risk-free calculation across training, validation and evaluation. Saved the outputs and then added the interpretation.
- **Files changed:** `02_allocation_project.ipynb` and `docs/RESEARCH_LOG.md` in the presentation export.
- **Verification:** Ran all cells from a fresh Python 3.12.16 kernel via `nbclient` using the existing course environment. Original benchmark, training-budget, model performance, Sharpe, objective and accounting outputs reproduced as saved. For every candidate, the differentiable net weekly returns and annualized net Sharpe matched the evaluation simulator on the same 259 training and 105 validation rows to absolute tolerance `1e-12`. The evaluation risk-free series matched the archived reference. Verified the same 722 evaluation weeks and 14 annual folds, with turnover charged on the stitched path. Both paired Sharpe point differences matched differences from the performance table to absolute tolerance `1e-12`. The run reused the 3,000 existing circular eight-week block draws, seed 26.

  ```bash
  JUPYTER_PATH=<legacy-local-path> JUPYTER_RUNTIME_DIR=../runtime IPYTHONDIR=../ipython MPLCONFIGDIR=../mplconfig <legacy-local-path> ../verify_sharpe_training.py
  ```

- **Validation results:** Validation dates are 2011-01-03 through 2012-12-31 on the execution calendar. Validation selected 10 steps.

  | Steps | Training net Sharpe | Validation net Sharpe |
  |---:|---:|---:|
  | 10 | 0.8920 | 1.1587 |
  | 30 | 1.2907 | 0.9500 |
  | 60 | 1.4979 | 0.8600 |

- **Evaluation results:** The 722 execution dates run from 2013-01-07 through 2026-11-02.

  | Portfolio | Net Sharpe | Annualized growth | Annualized volatility | Max drawdown | Mean weekly turnover | Annualized return–variance objective |
  |---|---:|---:|---:|---:|---:|---:|
  | Original network | 0.6993 | 8.67% | 10.08% | 21.71% | 8.88% | 8.29% |
  | Sharpe-trained network | 0.6694 | 7.02% | 7.97% | 19.18% | 9.50% | 6.76% |
  | Equal weights | 0.8004 | 8.48% | 8.41% | 16.65% | 6.41% | 8.12% |
  | Fitted fixed mix | 0.6281 | 10.23% | 14.32% | 31.77% | 6.49% | 9.72% |

  | Sharpe-trained network minus | Sharpe difference | 95% paired interval |
  |---|---:|---:|
  | Equal weights (primary) | −0.1310 | [−0.2562, −0.0102] |
  | Original network (secondary) | −0.0299 | [−0.1655, +0.1053] |

- **Interpretation:** Direct Sharpe training lowered observed evaluation Sharpe relative to both benchmarks. The primary interval lies entirely below zero. The secondary interval includes zero and allows for either direction. The comparison is exploratory and conditions on the fitted models. Stopped after the planned comparison.
- **Problems and deviations:** The temporary verification script initially expected 103 validation weeks and aborted before saving the first execution. The presentation notebook's saved split shows 105 weeks. Corrected the assertion and replayed the same configuration without inspecting or using the discarded evaluation outputs. No other budget was evaluated. The shared Git checkout remained unavailable, so the changes are in the presentation export only.
- **LLM use (course declaration):** This Codex / GPT-6 session implemented the exploratory loss, ran the planned comparison, checked simulator equivalence and saved the notebook and research record.
