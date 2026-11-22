# A1 implementation and acceptance plan — S00–S10

**Stage 1 ends here for human review.** Only acquisition metadata, draft risk/seal scaffolding,
synthetic non-training guard tests and runtime feasibility were authorized. No task below authorizes
automatic continuation from this draft. Study 1 v1.1 remains untouched on its tag/main branch.

Every task: short plan, tests before/with new code, format/lint, strict mypy, fast suite, source
boundary scan, Study 1 preservation/frozen-test check, new Study 2 decision/session log, commit
and push study2. No modification of Study 1 numerical modules or frozen tests. All real results
go to a separate `results/study2/` namespace, with atomic immutable publication and own manifests.

| Task | Work | Acceptance checks |
|---|---|---|
| S00 — Data and protection | Review draft; verify original snapshot by its hashes, VIX quote chronology/quality on allowed development data; preserve sealed EFA/EEM opaque files. Stage 1 acquired the new files; full research validation remains pending. | New acquisition retry/refusal tests; original file bytes and tags unchanged; no EFA/EEM decoder calls before unseal; metadata matches hashes; no new OOS statistics used to choose anything. Fail missing/stale required inputs rather than silently adjusting the sample. |
| S01 — Causal risk features | Finalize HAR definition after review; implement full 35+4 feature/sequence pipeline, fixed column order and per-fold frozen test forecasts; add guarded dev-only construction. Current risk module is a tested synthetic prototype, not a production training runner. | Hand HAR target/window/forecast arithmetic; backward VIX/stale tests; poison after train end and after decision; HAR coefficients, all 39-column normalizers and training sequences bit-identical; whole dev-input invariance under post-2012 poison; target exits/horizons settled by fitting end; no inherited fitted-state reads. |
| S02 — Sleeve D and ticker roles | A/B/C unchanged; add D=(0,0,0,1), equal-sleeve/asset references and equity-role adapter. Preserve original six sleeve-shadow features. | Exact D allocation; simplex accounting and shared-simulator differential tests; no additional asset dimension; A1a legacy sleeves/feature values match definitions; EFA/EEM role tests synthetic only; forbid SPY leakage into substituted equity; report total SHY separately from D. |
| S03 — Equal anchor and fresh models | Dimension-aware new controllers preserving architectures, residual/projection, init, stochastic layers and training recipe; fresh diagnostic static baseline only for lambda/ladder/guards. | Exact uniform init for three/four outputs; gradients, finite projections, CPU/float64/determinism; parameter counts; fresh optimizer/state per fold/variant/universe; no loaded Study 1 normalizers/weights/allocations; one/two-worker bit equivalence on synthetic mini paths. |
| S04 — Controls and full poisoning | Implement the exact approved synthetic risk generator and noise/control adaptations; run inherited controls for A1a/A1b once, then again only as the predeclared post-calibration gate in S05. Do not retry exclusions. | Overfit/last-day/sequence/noise admission rules; risk-control mean CEQ criteria and all per-dataset outcomes; day/weekly generator timing hand cases; no conditional-mean signal; actual production trainer and every architecture's trained state dict byte-identical after future poison; execute the deferred tiny trained-state regression too. Any required failure stops; optional failure excludes. |
| S05 — Separate dev-only calibration | Each ablation's fresh lambda rule and T07 optimizer/checkpoint grid; normalizer/HAR bounds use the dev-training split; record every configuration, tie-break and exclusion. | Post-dev poison cannot change inputs/selected result; all configurations/seeds/checkpoints present; prefix/RNG equivalence; no Sharpe selection; fresh dev static for lambda only; common secondary CEQ lambda declared; post-selection controls once; no runner-up reinstatement. Measure dev-only preparation cost/resources before extrapolating, never a new real OOS timing fit. |
| S06 — Freeze | Human resolves draft questions and runtime stop, accepts design; mechanically fill selected settings into new Study 2 config, mark frozen, commit/tag separately and publish a freeze proof pointing at that commit. | Full Study 2 controls/causal tests pass; new protocol/config raw hashes match Git commit; same allowed objects/settings for E1/E2; original freeze/tag untouched; E1/E2 still sealed; trained-parameter guard actually executed before freeze. No real A1 OOS result inspected. |
| S07 — A1a full run | Human-authorized complete 14-fold x four-candidate x ten-seed walk-forward, fresh fit per fold; retain admitted/excluded status, no tuning. | Completion/hashes/provenance for all required jobs; old source-state paths inaccessible; exact ensemble/target/stitching replay through shared simulator; all seeds retained; unknown session stops remain unknown. No A1a result may alter A1b. |
| S08 — A1b full run | Same full design with 39 inputs/four sleeves, independent fresh objects and namespace. | Same complete job/hash/continuous-simulation checks; actual worker/peak memory recorded, CPU/float64/one thread; no implicit resource-design reduction; cash and target exposure accounting; no EFA/EEM decoding. |
| S09 — Primary and secondary analysis | Evaluate once: primary vs equal anchor, 22 fixed secondary endpoints/Holm, registered placebo/bootstrap, diagnostics/2022, all seeds. Only the isolated final comparison script can read Study 1 committed final tables, and only at this step. Publish primary-completion receipt. | Hand metrics/centered-bootstrap p-values/Holm ties and missing endpoints; exact date/rf pairing; both paths use common lambda for cross-variant CEQ; original A hashes and numbers retained; all guards enforced including diagnostic-static and equal-anchor checks; no cherry-picking. Receipt binds completed primary artifact hash, freeze commit and UTC. |
| S10 — Sealed confirmation | After explicit human command, open both E1/E2 together and run identical A1b code/settings once per equity role; no per-universe choices or calibration. | Receipt UTC strictly after freeze and completed primary; freeze/config/manifest/file hashes reverified before every decoder call; only ticker role differs; exact original calendars/corporate actions checked after unseal, fail conservatively; four-endpoint Holm confirmation family, all outcomes retained. No replacement universe or tuning after failure. |

## Launcher/status reuse plan

Reuse reviewed platform-neutral atomic publication, process leases and RAM-budget concepts by
import only where the source is demonstrably free of Study 1 state/path assumptions. Reuse the
Windows supervisor/Job Object, sleep-inhibition and process-tree cleanup mechanism through a new
Study 2 wrapper. **Do not call the old `aatc t10` controller or status entry point:** they bind to
Study 1 run paths, source guards and scratch comparisons. Do not edit the original launcher/status
scripts. New wrappers use A1a/A1b/E1/E2 namespaced locks, logs, manifests, per-session timing,
separate resume signatures and a read-only Study 2 status implementation. No launcher is started
or promised unchanged in stage 1. A cold independent synthetic mini and worker-count comparison
replace the Study 1 scratch-run dependency; no old fitted allocations may be loaded for that check.

## Human review needed before S00 continuation

- Daily squared-return HAR variance proxy, fixed next-five-session target and prefix-only training forecasts.
- Fresh diagnostic static fits solely to preserve lambda selection/full ladder/guards, never as anchors;
  A1b lambda as the common secondary utility, unchanged in E1/E2.
- The 22-endpoint secondary Holm family, bootstrap p-value definition and four-endpoint confirmation criterion.
- Exact risk-control daily-to-weekly synthetic construction and the inability of that bundled control
  alone to attribute gains specifically to risk information rather than a cash tilt.
- Runtime authorization: historical-RAM estimates exceed ten hours, and D-040 applies only to old T10.
  No reduced epoch schedule, pool choice or multi-night launch has been selected.
- Sealed corporate-action/calendar feasibility cannot be settled without unsealing; inherited data
  validation may stop confirmation. Approval now is not authorization to unseal or run training.
