"""Locked one-time evaluation, fixed-horizon training and paired inference."""

import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

# Pytest also imports this filename as a top-level module in a src-layout checkout.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aif import ladder, manifest, metrics, train, tune
from aif.data import build_calendar, build_dataset, load_daily
from aif.folds import final_split, make_folds


def stationary_bootstrap(champion, benchmark, *, gamma, expected_block_weeks, n_resamples, seed,
                         periods_per_year=52):
    """Resample paired weeks, with circular geometric blocks common to every policy.

    For a non-ensemble champion, the statistic is the mean of individual seed
    CEs minus the benchmark CE (the same mean over seeds as the ladder scores).
    Each seed retains its own portfolio and costs.
    """
    series = np.atleast_2d(np.asarray(champion, dtype=np.float64))
    base = np.asarray(benchmark, dtype=np.float64)
    if (series.ndim != 2 or base.ndim != 1 or series.shape[1] != len(base) or len(base) < 2
            or not np.isfinite(series).all() or not np.isfinite(base).all()
            or expected_block_weeks < 1 or n_resamples < 1):
        raise ValueError("Expected aligned finite weekly series and a positive bootstrap budget")
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples)
    n = len(base)
    def ce(values):
        return periods_per_year * (values.mean(axis=-1) - gamma / 2 * values.var(axis=-1, ddof=1))
    for first in range(0, n_resamples, 128):
        size = min(128, n_resamples - first)
        starts = rng.integers(n, size=(size, n))
        restart = rng.random((size, n)) < 1 / expected_block_weeks
        restart[:, 0] = True
        positions = np.arange(n)
        last = np.maximum.accumulate(np.where(restart, positions, 0), axis=1)
        indices = (np.take_along_axis(starts, last, axis=1) + positions - last) % n
        samples[first:first+size] = np.mean([ce(s[indices]) for s in series], axis=0) - ce(base[indices])
    lower, upper = np.quantile(samples, [.05, .95])
    return dict(mean=float(samples.mean()), lower_90=float(lower), upper_90=float(upper),
                share_nonpositive=float(np.mean(samples <= 0)))


def interpret(ce_difference, share_nonpositive, share_max):
    """Pre-registered reading of the final test (docs/PROTOCOL.md, rule a)."""
    if not ce_difference > 0:
        return "no out-of-sample edge"
    return "statistically supported edge" if share_nonpositive < share_max else "suggestive but inconclusive"


def _train_seed(spec, config, x, development, updates, seed, fee, gamma):
    """Take exactly the prescribed AdamW steps (chosen on the inner block B_T). No test batch enters training."""
    k, _ = tune._strategy(spec, config)
    model = tune._model(spec, config, x.shape[-1], seed)
    train.fit_fixed(model, tune._batch(x, development), lr=config["lr"], weight_decay=config["weight_decay"],
                    updates=updates, fee=fee, k=k, gamma=gamma, seed=seed)
    return model


OUTPUTS = ("summary.csv", "cost_table.csv", "bootstrap.csv", "final.png")
_RECOVERY = "Manual recovery requires a dated entry in docs/DECISIONS.md before deleting results/final/."


class PreflightError(RuntimeError):
    """The final test (or rehearsal) cannot run; nothing was locked or evaluated."""


def _lock_tmp(lock):
    """The temporary file of an atomic LOCK write; it is bookkeeping, not a test output."""
    return lock.with_name(lock.name + ".tmp")


def _test_outputs(lock):
    """Published outputs and output temp files in the LOCK's directory (LOCK.tmp excluded)."""
    try:
        files = list(lock.parent.iterdir())
    except FileNotFoundError:
        return []
    return sorted(f.name for f in files
                  if f.name != _lock_tmp(lock).name and (f.name in OUTPUTS or f.suffix == ".tmp"))


def _not_resumable(lock, record):
    """Why an existing LOCK cannot be resumed, or None if test evaluation cannot have started."""
    if not isinstance(record, dict) or record.get("status") != "started":
        return "its status is not 'started'"
    if "test_metrics_computed" not in record:
        return "it predates the test_metrics_computed flag"
    if record["test_metrics_computed"] is not False:
        # The flag is set just before the first test-period evaluation: it may have started.
        return "a test-period metric was already computed"
    leftovers = _test_outputs(lock)
    if leftovers:
        return f"test outputs exist ({', '.join(leftovers)})"
    return None


def check_final_lock(lock, *, resume=False):
    """Refuse a second final run. With resume=True, return the record of a resumable LOCK.

    A LOCK is resumable only if its status is 'started', test_metrics_computed is exactly false and
    results/final holds no test outputs (LOCK.tmp does not count); every other LOCK is final.
    Without a LOCK, a fresh start is refused when test outputs exist (the LOCK was deleted).
    """
    try:
        content = lock.read_bytes()
    except FileNotFoundError:
        if resume:
            raise RuntimeError(f"--resume-final: there is no {lock} to resume. "
                               "Start the final test with --step T --final.") from None
        leftovers = _test_outputs(lock)
        if leftovers:
            raise RuntimeError(f"Final evaluation refused: test outputs exist in {lock.parent} "
                               f"({', '.join(leftovers)}) although {lock.name} is missing; the LOCK was "
                               f"deleted after an earlier final run. {_RECOVERY}") from None
        return None
    try:
        record = json.loads(content)
    except ValueError:
        record = {}
    status = record.get("status") if isinstance(record, dict) else None
    if status == "done":
        raise RuntimeError("Final evaluation already locked (done): the final results have been published. "
                           "LOCK is final.")
    reason = _not_resumable(lock, record)
    if reason is None:
        if resume:
            return record
        raise RuntimeError("Final evaluation already locked (started): an earlier run stopped before any "
                           "test-period metric was computed. Resume it with --step T --final --resume-final "
                           "(scripts/run.ps1 -Step T -Final -ResumeFinal).")
    raise RuntimeError(f"Final evaluation already locked ({status or 'unknown status'}). LOCK is final: "
                       f"{reason}. An earlier run may have crashed. {_RECOVERY}")


def _write_lock(lock, record):
    """Atomic rewrite of the LOCK record (tmp file, then os.replace)."""
    tmp = _lock_tmp(lock)
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, lock)


def _create_lock(lock, record):
    """Publish the first LOCK atomically: the complete record in LOCK.tmp, then a hard link to LOCK.

    os.link fails if LOCK exists (FileExistsError), so a stop at any point leaves either no LOCK or a
    complete one, never an empty LOCK. A leftover LOCK.tmp is harmless and is overwritten.
    """
    tmp = _lock_tmp(lock)
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    try:
        os.link(tmp, lock)
    except FileExistsError:
        tmp.unlink(missing_ok=True)
        check_final_lock(lock)
        raise
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise PreflightError(f"Cannot create {lock} atomically: creating a hard link failed "
                             f"({type(exc).__name__}: {exc}); the file system of results/ must support "
                             "hard links (NTFS or a POSIX file system). Nothing was locked or evaluated.") from exc
    tmp.unlink(missing_ok=True)


def identity(champion, spec) -> dict:
    """What a final LOCK is bound to: champion step, spec, its selection.json bytes and the run manifest."""
    return dict(champion_step=champion,
                spec_hash=hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest(),
                selection_sha256=ladder.selection_sha256(champion),
                manifest_id=manifest.current()["manifest_id"])


def preflight(final: bool, *, rehearse=False):
    """Prepare everything the run needs before results/final/LOCK exists; computes no test metric.

    Imports the Agg plotting backend, loads the champion and its selection, reads the ZIP (load_daily
    verifies its SHA-256), builds the calendar, split, features, standardisation and one model
    instance exactly as the run does, and writes and deletes a probe file in the output directory.
    --final uses the champion's configuration for T (selected on B_0..B_{n-1} and B_T) and U_T;
    --rehearse uses the last outer fold, its own configuration and U, and no test rows.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    champion, spec = ladder.current_champion() if rehearse else ladder.final_champion()
    if not champion or spec["model.kind"] == "equal_weight":
        raise ladder.LadderError("Final evaluation requires a decided model champion")
    selected = ladder.selection(champion)
    p = ladder.protocol()
    target = str(len(p["folds"]["validation_blocks"]) - 1) if rehearse else tune.T
    config, updates = selected["configs"][target], int(selected["updates"][target])
    # Same data window logic as the ladder steps: respect data.start_year and the feature warm-up.
    start = tune._start(spec, config, p)
    features = tune._feature_spec(spec, config, p)
    daily = load_daily(final=final is True, start=tune._warmup(spec, config, p), root=ladder.ROOT, protocol=p)
    calendar = build_calendar(daily.index)
    fold = (make_folds(calendar, p, train_start=start)[-1] if rehearse
            else final_split(calendar, p, final=True, train_start=start))
    ds = build_dataset(daily, calendar, features)
    development, test = tune._investable(ds.slice(fold.train_idx)), ds.slice(fold.val_idx)
    if not len(development.weeks) or not len(test.weeks):
        raise ValueError("Empty development or evaluation window")
    x, v = train.standardise_split(development, test)
    seeds = p["tuning"]["stage2_seeds"]
    if spec["model.kind"] == "linear":  # a linear fit does not depend on the seed, as in the ladder
        seeds = seeds[:1]
    tune._model(spec, config, x.shape[-1], seeds[0])
    k, alpha = tune.one_over_n_strategy(spec, config, updates)  # U = 0: the weekly 1/N benchmark itself
    floor_ds = build_dataset(daily, calendar, {}).slice(fold.val_idx)
    momentum_ds = build_dataset(daily, calendar, {"momentum": [26]}).slice(fold.val_idx)
    out = ladder.directory("final", dry_run=rehearse)
    out.mkdir(parents=True, exist_ok=True)
    probe = out / f".preflight-{os.getpid()}.probe"
    try:
        probe.write_bytes(b"probe")
    finally:
        probe.unlink(missing_ok=True)
    return dict(plt=plt, champion=champion, spec=spec, config=config, p=p, test=test, x=x, v=v,
                development=development, updates=updates, seeds=seeds, k=k, alpha=alpha,
                floor=tune.equal_weight(floor_ds), momentum=tune.momentum_tercile(momentum_ds))


def _check_identity(record, expected):
    """Refuse a resume unless the LOCK was written for exactly this champion, selection and manifest."""
    differing = [k for k in expected if record.get(k) != expected[k]]
    if differing:
        raise RuntimeError(f"LOCK is final: it was written for {record.get('champion_step')} "
                           f"(spec {str(record.get('spec_hash'))[:12]}, selection "
                           f"{str(record.get('selection_sha256'))[:12]}, manifest {str(record.get('manifest_id'))[:12]}), "
                           f"not for {expected['champion_step']} (differs: {', '.join(differing)}). {_RECOVERY}")


def _open_lock(lock, expected, resume):
    """Write a new LOCK, or take over a resumable one (attempts + 1, resumed_at appended)."""
    now = datetime.now(timezone.utc).isoformat()
    if resume:
        record = check_final_lock(lock, resume=True)  # re-checked after the preflight
        _check_identity(record, expected)
        record["attempts"] = int(record.get("attempts", 1)) + 1
        record["resumed_at"] = [*record.get("resumed_at", []), now]
        _lock_tmp(lock).unlink(missing_ok=True)  # left by a stop during an earlier LOCK rewrite
        _write_lock(lock, record)
        return record
    record = dict(status="started", timestamp=now, **tune.git_stamp(), **expected,
                  test_metrics_computed=False, attempts=1, resumed_at=[])
    _create_lock(lock, record)
    return record


def run_final(final: bool, *, rehearse=False, workers=1, resume=False):
    """Run the one-time final test (or the development-data rehearsal) and return the summary rows.

    Order: LOCK check, preflight (no LOCK yet), LOCK with test_metrics_computed false, training on
    development data for every cost level, flag set to true, then every test-period metric.
    """
    if final and rehearse:
        raise ValueError("--rehearse and --final are mutually exclusive")
    if final is not True and not rehearse:
        raise RuntimeError("The final test requires --final")
    if resume and final is not True:
        raise ValueError("--resume-final requires --final")
    if workers < 1:
        raise ValueError("workers must be positive")
    if not rehearse:  # committed code and the results' manifest, also when called directly
        manifest.gate()
    # ---- Lock check, preflight, lock
    out = ladder.directory("final", dry_run=rehearse)
    lock = out / "LOCK"
    expected = None
    if not rehearse:
        record = check_final_lock(lock, resume=resume)
        champion_now, spec_now = ladder.final_champion()
        expected = identity(champion_now, spec_now)
        if resume:  # before any input is reopened
            _check_identity(record, expected)
    try:
        ctx = preflight(final, rehearse=rehearse)
    except Exception as exc:
        raise PreflightError(f"Preflight failed, nothing was locked or evaluated: "
                             f"{type(exc).__name__}: {exc}") from exc
    champion, spec, config, p = ctx["champion"], ctx["spec"], ctx["config"], ctx["p"]
    test, x, v, development = ctx["test"], ctx["x"], ctx["v"], ctx["development"]
    updates, seeds, k, alpha, floor = ctx["updates"], ctx["seeds"], ctx["k"], ctx["alpha"], ctx["floor"]
    gamma, default = p["objective"]["gamma"], p["objective"]["kappa_bp"]
    if not rehearse:
        record = _open_lock(lock, expected, resume)

    # ---- Retraining per cost level on development data only (frozen vs retrained evaluation)
    def retrain(bp):
        if updates == 0:  # U_T = 0: nothing is trained, the champion is 1/N
            return [tune.Policy(test, tune.equal_weight(test).weights, k, alpha)]
        jobs = {s: (spec, config, x, development, updates, s, bp / 10000, gamma) for s in seeds}
        models = dict(tune._jobs(_train_seed, jobs, workers))
        weights = [train.predict_weights(models[s], v, test.mask) for s in seeds]
        if spec["strategy.ensemble"] != 1:
            weights = [np.mean(weights, axis=0)]
        return [tune.Policy(test, w, k, alpha) for w in weights]

    trained = {bp: retrain(bp) for bp in [default, *(b for b in p["evaluation"]["cost_grid_bp"] if b != default)]}
    frozen = trained[default]
    if not rehearse:
        # From here on test evaluation may have started: the LOCK can no longer be resumed.
        record["test_metrics_computed"] = True
        _write_lock(lock, record)
    tested = [policy.execute(default / 10000) for policy in frozen]
    base = floor.execute(default / 10000)
    momentum = ctx["momentum"]
    summary = []
    for name, runs in (("champion", tested), ("1/N", [base]),
                       ("momentum_top_tercile (report only)", [momentum.execute(default / 10000)])):
        stats = pd.DataFrame([metrics.summary(r, base, gamma) for r in runs]).mean().to_dict()
        summary.append(dict(policy=name, champion_step=champion, weeks=len(base.net), **stats))
    cost = []
    for bp in p["evaluation"]["cost_grid_bp"]:
        fee = bp / 10000
        runs = tested if bp == default else [policy.execute(fee) for policy in frozen]
        retrained = runs if bp == default else [policy.execute(fee) for policy in trained[bp]]
        cost.append({"kappa_bp": bp, "1/N": metrics.annual_ce((base if bp == default else floor.execute(fee)).net, gamma),
                     "momentum_top_tercile": metrics.annual_ce(momentum.execute(fee).net, gamma),
                     "frozen": np.mean([metrics.annual_ce(r.net, gamma) for r in runs]),
                     "retrained": np.mean([metrics.annual_ce(r.net, gamma) for r in retrained]),
                     "frozen_turnover": np.mean([r.turnover.mean() for r in runs]),
                     "retrained_turnover": np.mean([r.turnover.mean() for r in retrained])})
    # ---- Paired bootstrap, pre-registered reading, atomic publication
    net = np.array([r.net for r in tested])
    inference = stationary_bootstrap(net, base.net, gamma=gamma, **p["evaluation"]["bootstrap"],
                                     periods_per_year=p["objective"]["periods_per_year"])
    pd.DataFrame(summary).to_csv(out / "summary.csv.tmp", index=False)
    pd.DataFrame(cost).to_csv(out / "cost_table.csv.tmp", index=False)
    edge = summary[0]["annual_ce"] - summary[1]["annual_ce"]
    inference.update(ce_difference_5bp=float(edge), verdict=interpret(
        edge, inference["share_nonpositive"], p["interpretation"]["share_nonpositive_max"]))
    pd.DataFrame([inference]).to_csv(out / "bootstrap.csv.tmp", index=False)
    plt = ctx["plt"]
    fig, ax = plt.subplots(figsize=(8, 4))
    dates = test.weeks["next execution"]
    ax.plot(dates, np.mean((1 + net).cumprod(axis=1), axis=0), label=f"{champion} (mean wealth over seeds)")
    ax.plot(dates, (1 + base.net).cumprod(), label="1/N")
    ax.set(ylabel="Growth of one unit after costs", xlabel="Execution close")
    ax.legend()
    fig.tight_layout()
    try:
        fig.savefig(out / "final.png.tmp", format="png")
    finally:
        plt.close(fig)
    # Publish the summary last. A previous rehearsal may already have a complete set.
    if rehearse:
        (out / "summary.csv").unlink(missing_ok=True)
    for name in ("cost_table.csv", "bootstrap.csv", "final.png", "summary.csv"):
        os.replace(out / (name + ".tmp"), out / name)
    if not rehearse:
        record["status"] = "done"
        _write_lock(lock, record)
    return summary
