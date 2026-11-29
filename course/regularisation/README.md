# Supplementary course experiments

[Research record](../../docs/COURSE_RESEARCH.md) ·
[Classmate handover](../../docs/COURSE_HANDOFF.md)

These files extend the teaching branch. The frozen models, protocols,
historical results and archive scripts remain in their original locations.

| Read the saved outputs | Code and role |
| --- | --- |
| [Regularisation and historical comparison](results/), [report](../../docs/COURSE_REGULARISATION.md) | `course_regularisation.py` for smoke, estimates and explicit fit stages. `course_monitor.py`, `course_evaluation.py` and `course_lstm.py` support training, replay and LSTM diagnostics. |
| [Timing benchmarks](benchmarks/) | `course_benchmark.py` and `course_candidate_benchmark.py` ran sequential CPU measurements. Reuse the observations on the tested Mac when budgeting. |
| [Two-fold screen](priority_results/) | `course_candidate_screen.py` preserves the earlier screen and its own selection rule. The expanded screen supersedes it for presentation, with its own checkpoint and promotion rules. |
| [Expanded three-fold screen](expanded_results/) | `course_expanded.py` did the development work. `course_expanded_annual.py` checks confirmation before evaluating. The saved confirmation qualified no candidate. |
| [Economic experiments](economic_results/) | `course_economic.py` uses the saved matched Transformer weights and recomputes the development-only economic and predictive comparison. `course_economic_models.py` contains its timing, cash and forecasting helpers. |

Start with `scripts/check_course_share.py` from the repository root for
numerical verification. For any supplementary rerun, select a separate
output directory under `results/cache/`. The course CLI smoke stage is
deliberately small. Full archive retraining is a different workflow.

The per-seed JSON loss trajectories and the combined CSV/PNG show the same
regularisation runs in different forms. The CSV and figure are the shorter
presentation entry points. The per-seed trajectories retain checkpoint and
ablation evidence. Likewise, fold tables and summary tables coexist so that
the reported averages can be traced to individual decisions. Earlier
scripts and raw evidence are kept for that purpose. Environments, local
checkpoints, Python bytecode and plotting caches are ignored.
