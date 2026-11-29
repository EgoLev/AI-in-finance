# Handover for the course teammate

## What changed

The course branch adds a reproducible teaching notebook and corrects its
2012 validation boundary. It adds a smaller-Transformer and regularisation
comparison, synthetic LSTM diagnosis, staged validation screens, and
three economic follow-ups. The final audit adds a read-only numerical
verifier and uses saved Transformer allocations for a portable economic
replay. The archived group code, protocols and original results are
preserved. See [the central research record](COURSE_RESEARCH.md) for
exact provenance and the detailed experiment trail.

## What matters most

- The original Transformer beat its fitted static anchor by 0.032 Sharpe
  points, with an interval from −0.076 to +0.138. Equal sleeves scored
  higher Sharpe in that sample.
- The smaller model fit better on development. Its historical Sharpe was
  0.646 versus 0.647 for the archived Transformer. Its own fixed
  training-average mix reached 0.702 with lower turnover.
- Negative-Sharpe training advanced in development, with a gain below
  the threshold after additional seeds. The regime rule and the direct
  momentum predictors supplied weak evidence. The 10% cash overlay cut
  risk only modestly in these low-volatility validation folds.
- Both development and later historical comparisons reuse examined periods.
  Present them as exploratory, including the unsuccessful models.

## Read and run

1. [README](../README.md) for setup and the verification command.
2. [Research record](COURSE_RESEARCH.md) for the method, experiments and
   attribution; [audit](COURSE_SHARE_AUDIT.md) for evidence and limitations.
3. [Foundation notebook](../01_foundation.ipynb) for the worked trade and
   corrected split. [Original report](../notebooks/report.html) for the
   registered results.
4. [Supplementary index](../course/regularisation/README.md) for saved
   fold metrics and optional experiment commands.

From the root, use Python 3.12 and uv.

```bash
uv sync --locked --all-extras
uv run --locked python scripts/check_course_share.py
uv run --locked python course/regularisation/course_regularisation.py smoke
```

Open the notebook with that environment and select **Run All** for
the teaching walkthrough. Replaying saved metrics takes much less time
than retraining. The archived `--from-snapshot` command starts the original
many-hour experiment.

## Before submission

Run the verifier on your computer and record the date, platform and
checks that you independently reviewed. Agree on individual attribution
and complete the team-verification and LLM disclosure fields. This branch
preserves upstream Git ancestry after replaying our ZIP-based course commits.
Original raw-run directories are still needed for some legacy provenance
checks. See the [transfer record](COURSE_TRANSFER.md) and the audit of
the earlier ZIP-only checkout. Review any conditions on distributing the data snapshot before
wider publication.

## Presentation structure

1. State the economic question and show the three sleeves.
2. Walk through a decision close, next-open execution, realized label,
   and the validation trade that had to be excluded.
3. Show the original benchmark levels and paired uncertainty interval.
4. Explain the smaller network and the fixed training-average control
   for weekly timing.
5. Contrast one economic result with one predictive result. Volatility
   forecast error improved while the portfolio barely changed.
6. Close with costs, repeated development, historical reuse and what
   genuinely new data would add.
