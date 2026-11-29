# Freeze-time snapshots and current interpretation

The locked protocols, YAML comments, frozen recipes and registered result tables are
freeze-time snapshots. They record what was specified or exported at that point;
they are not continuously edited reports. Read them with the subsequent decisions
in [the decision log](../course/DECISIONS.md), especially D-118, D-120, D-122 and D-123.

The locked `study5.yaml` comment describing A1-S as “not tuned” is superseded:
A1-S was selected after inspecting development tuning and rho results through 1989;
its recipe was selected within the rho = 0.01 tuning rows (D-115 and D-118).
Neither pre-test nor test data was used for that selection.

The `exact_ceq_simplex` power-upper-bound explanation retained in PROTOCOL section 10
and the `study5.yaml` comment is retracted by D-120. Those locked bytes are preserved
for auditability. The original failed controls were deleted under D-118 and cannot
be replayed. Historical records disagree on whether M4 originally passed 95% or
100%; the deleted run cannot resolve that conflict. The later amended run is a
different experiment. Neither a new wording nor its successful outcome repairs the
original evidence gap.

[RESULTS](RESULTS.md) is the current interpretation of registered and descriptive
outputs. [POSTHOC](POSTHOC.md) identifies diagnostics selected after opening the test.
Nothing in those diagnostics changes a registered recipe, exclusion or verdict.
