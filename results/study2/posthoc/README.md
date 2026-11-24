# results/study2/posthoc: how to read these files

**Post-hoc exploratory (not pre-registered).** Read `docs/study2/POSTHOC.md` first. All files here are
descriptive and unadjusted, with no multiplicity family and no claim of significance. The design was
fixed before computing (D-076, `docs/plans/study2-posthoc.md`); no model was trained.

- Sample, dates, returns, rf, sleeve targets and the 1/N and diagnostic-static reference paths are
  A1a-derived and carry the label **hard stop 4 triggered; pre-registered leak checks passed; released
  under D-067**. The post-hoc portfolios are not A1a policies.
- `vol_managed*`: volatility-managed SPY from the saved forecaster-evaluation forecasts (never used by a
  Study 2 policy); `robust_static*`: training-row-only robust static anchors per annual fold. Michaud
  resampling was NOT executed (D-076 one-hour rule, D-077): no Michaud numbers exist.
- `block_role` says whether a bootstrap block length is the registered one (8) or a sensitivity (4, 13);
  it is not an inferential status.
