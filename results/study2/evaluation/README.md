# results/study2/evaluation: how to read these files

Read `docs/study2/RESULTS.md` first; it is the reference for interpretation. Labels that apply to
EVERY number in this folder:

- **A1a:** hard stop 4 triggered; pre-registered leak checks passed; released under D-067.
- **K:** sleeve C = EWC under D-072 [human] (EWJ and EWU failed the split check; EWC passed;
  selection by data eligibility only). The frozen protocol named EWJ.
- Design disclosure: A1 was designed after seeing Study 1's 2013-2026 results; its evidence on
  that period is weaker (PROTOCOL section 1). Ensembles are means of seeds 0-4.
- Registered inference: primary A1a contrast, Holm-26 slot 2, K Holm-2, forecaster Holm-12.
  Everything else (ladder, passive, 10-seed reference, per-seed and per-model rows, diagnostics)
  is descriptive. In `tables/contrasts.csv` and `primary.json`, `block_role` only says whether the
  bootstrap block length is the registered one (8) or a sensitivity (4, 13); it is not the
  inferential status of the contrast. The `group` column states the status.
- `integrity.json`: 93/96 checks passed; three disclosed failures (see RESULTS.md section 2).
- `independent_check.json`: numpy-only recomputation; it is an implementation check, not a new data source.
