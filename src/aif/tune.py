"""Deterministic search, fold refits and resumable single-writer trial records."""

import csv
import hashlib
import json
import multiprocessing
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from . import ladder, train
from .backtest import run_backtest
from .data import Dataset, Standardizer, build_calendar, build_dataset, load_daily
from .folds import make_folds
from .metrics import annual_ce
from .models import LinearScore, MLP, scores_to_weights


class ProtocolChanged(RuntimeError):
    """The current protocol has no recorded amendment."""


class ResumeMismatch(RuntimeError):
    """A persisted fit used a different configuration from the regenerated draw."""


def protocol_hash(protocol_path: str | Path) -> str:
    """Hash of the protocol file and every step file; the amendment guard compares it."""
    protocol_path = Path(protocol_path)
    digest = hashlib.sha256()
    for path in [protocol_path, *sorted(protocol_path.parent.glob("L*.yaml"), key=lambda f: f.name)]:
        data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        digest.update(path.name.encode("utf-8") + b"\0" + data + b"\0")
    return digest.hexdigest()


def _recorded_hashes():
    """Protocol hashes stored with earlier results: trial rows and every step's selection.json."""
    hashes = set()
    trials = ladder.ROOT / "results/trials.csv"
    if trials.exists():
        hashes |= {row.get("protocol_hash") for row in _rows(trials, repair=False, finite_only=False)}
    for path in (ladder.ROOT / "results").glob("L*/selection.json"):
        try:
            hashes.add(json.loads(path.read_text(encoding="utf-8")).get("protocol_hash"))
        except ValueError:
            hashes.add(None)
    return hashes


def check_protocol_guard() -> None:
    """Raise unless all recorded results carry the current hash or a dated amendment names it."""
    digest = protocol_hash(ladder.ROOT / "configs/protocol.yaml")
    if _recorded_hashes() <= {digest}:
        return
    doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    section = re.search(r"^## Protocol amendments\s*$\n(.*?)(?=^#{1,2} |\Z)", doc, re.M | re.S)
    for line in section.group(1).splitlines() if section else []:
        stamp = re.search(r"\b\d{4}-\d{2}-\d{2}\b", line)
        if stamp and digest[:12] in line:
            try:
                date.fromisoformat(stamp.group())
                return
            except ValueError:
                pass
    raise ProtocolChanged(f"Record a dated Protocol amendments entry containing {digest[:12]} "
                          "in docs/DECISIONS.md before continuing.")


CODE_ROOT = Path(__file__).resolve().parents[2]
# Paths whose uncommitted changes can affect results; results/ and docs/ are written during a run.
RESULT_CODE = ("src", "configs", "run.py", "requirements.txt", "data")


def _git(args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL)


def git_commit(cwd=CODE_ROOT):
    """Current commit hash, stamped on every trial row; "no-git" without git, repository or commit."""
    try:
        return _git(["rev-parse", "--verify", "HEAD"], cwd).strip()
    except (OSError, subprocess.SubprocessError):
        return "no-git"


def git_dirty(cwd=CODE_ROOT):
    """True if code that affects results has uncommitted or untracked changes; "unknown" without git."""
    try:
        return bool(_git(["status", "--porcelain", "--untracked-files=all", "--", *RESULT_CODE], cwd).strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def git_stamp(cwd=CODE_ROOT):
    """git_commit and git_dirty as stored with trial rows, selection.json and the final LOCK."""
    commit = git_commit(cwd)
    return dict(git_commit=commit, git_dirty="unknown" if commit == "no-git" else git_dirty(cwd))


# ---- Random search space and amendment guard ------------------------------------------------


def sample_configs(step_cfg: dict, protocol: dict, n: int | None = None) -> list[dict]:
    """Draw a step's deterministic random-search configurations (the same count for every step)."""
    tuning = protocol["tuning"]
    step = step_cfg["step"]
    rng = np.random.default_rng([tuning["search_seed"], int(step[1:])])
    space = dict(tuning["common_search"]) if step_cfg["kind"] == "learn" else {}
    space.update(step_cfg.get("search", {}))
    configs = []
    for i in range(tuning["n_configs"] if n is None else n):
        config = {"config_id": f"{step}-{i:02d}"}
        for name, dist in space.items():
            kind = dist["dist"]
            if kind == "choice":
                config[name] = dist["values"][rng.integers(len(dist["values"]))]
            elif kind == "uniform":
                config[name] = rng.uniform(dist["low"], dist["high"])
            elif kind == "loguniform":
                config[name] = np.exp(rng.uniform(np.log(dist["low"]), np.log(dist["high"])))
            else:
                raise ValueError(f"Unknown distribution {kind!r}")
        configs.append(config)
    return configs


def shrinkage_table(protocol: dict) -> pd.DataFrame:
    """Cumulative AdamW shrinkage 1-(1-lr*wd)^n at the corners of the search space."""
    space = protocol["tuning"]["common_search"]
    rows = [(lr, wd, n, -np.expm1(n * np.log1p(-lr * wd)))
            for lr in (space["lr"]["low"], 1e-2, space["lr"]["high"])
            for wd in (space["weight_decay"]["low"], 1e-2, space["weight_decay"]["high"])
            for n in (100, 500, 2000)]
    return pd.DataFrame(rows, columns=["lr", "weight_decay", "updates", "shrinkage"])


# ---- Data, features and one refit ------------------------------------------------------------


def _feature_spec(spec, config, p):
    if spec["model.kind"] == "equal_weight":
        return {}
    ev = p["evaluation"]
    momentum = (ev["momentum_lookbacks_weeks"] if spec["features.momentum"] == "multi"
                else [config["momentum_lookback_weeks"]])
    return dict(momentum=momentum,
                vol=[config["vol_window_weeks"]] if spec["features.vol"] == "single" else [],
                cross_sectional_norm=(config["cross_sectional_norm"] if spec["features.cross_sectional_norm"] == "tuned"
                                      else spec["features.cross_sectional_norm"]),
                market_state=[ev["market_state_window_weeks"]] if spec["features.market_state"] == "vol_trend" else [])


def _start(spec, config, p):
    year = spec.get("data.start_year", int(p["data"]["development_start"][:4]))
    return f"{int(config['train_start_year'] if year == 'tuned' else year):04d}-01-01"


@lru_cache(maxsize=4)
def _daily(root, start):
    daily = load_daily(start=start, root=root)
    return daily, build_calendar(daily.index)


@lru_cache(maxsize=12)
def _dataset(root, start, features):
    daily, calendar = _daily(root, start)
    return build_dataset(daily, calendar, json.loads(features))


def _warmup(spec, config, p):
    """Data start: early enough for the training start and the longest feature window."""
    start = _start(spec, config, p)
    features = _feature_spec(spec, config, p)
    longest = max([1, *features.get("momentum", []), *features.get("vol", []), *features.get("market_state", [])])
    return min(p["data"]["warmup_start"],
               (pd.Timestamp(start) - pd.Timedelta(weeks=longest + 1)).date().isoformat())


def _investable(ds):
    """Drop leading training weeks in which no industry has a complete feature history yet
    (a start near the first row of the ZIP combined with a long lookback)."""
    keep = ds.mask.any(axis=1)
    return ds if keep.all() else ds.slice(np.flatnonzero(keep))


def feature_effect(step_cfg, parent, challenger_spec, p, seed=0):
    """Largest weight change a feature step can cause in a probe model of the challenger's class.

    The probe has non-zero random parameters. New feature columns are compared against zeroed
    columns; a changed transformation (for example the cross-sectional normalisation) is compared
    against the champion's features. Zero means the step cannot change any portfolio.
    """
    config = {**parent["config"], **sample_configs(step_cfg, p, 1)[0]}
    new, base = (_fold_data(spec, config, 0, p)[0] for spec in (challenger_spec, parent["spec"]))
    scaler = Standardizer().fit(new.X, new.mask)
    x = scaler.transform(new.X)
    fresh = [i for i, name in enumerate(new.feature_names) if name not in base.feature_names]
    if fresh:
        other = x.copy()
        other[..., fresh] = 0.
    else:
        other = Standardizer().fit(base.X, base.mask).transform(base.X)
        if other.shape != x.shape or not base.mask.shape == new.mask.shape:
            return float("inf")
    generator = torch.Generator().manual_seed(seed)
    if challenger_spec["model.kind"] == "linear":
        model = LinearScore(x.shape[-1])
        weight = model.linear.weight
    else:
        model = MLP(x.shape[-1], 4, 1, "tanh", 0., seed)
        weight = model.output.weight
    with torch.no_grad():
        weight.copy_(torch.randn(weight.shape, generator=generator, dtype=torch.float64))
        mask = torch.as_tensor(new.mask)
        a = scores_to_weights(model, torch.as_tensor(x), mask)
        b = scores_to_weights(model, torch.as_tensor(other), mask)
    return float((a - b).abs().max())


def _fold_data(spec, config, index, p):
    start = _start(spec, config, p)
    features = _feature_spec(spec, config, p)
    ds = _dataset(ladder.ROOT, _warmup(spec, config, p), json.dumps(features, sort_keys=True))
    fold = make_folds(ds.weeks, p, train_start=start)[index]
    return _investable(ds.slice(fold.train_idx)), ds.slice(fold.val_idx)


def _model(spec, config, n_features, seed):
    if spec["model.kind"] == "linear":
        return LinearScore(n_features)
    return MLP(n_features, **{k: config[k] for k in ("width", "depth", "activation", "dropout")}, seed=seed)


def _batch(x, ds):
    return tuple(torch.as_tensor(a, device="cpu") for a in (x, ds.growth, ds.mask))


@dataclass
class Policy:
    """A frozen policy: target weights on a dataset with its rebalancing frequency k and overlay alpha."""
    data: Dataset
    weights: np.ndarray
    k: int = 1
    alpha: float = 1.

    def execute(self, fee, k=None):
        return run_backtest(self.weights, self.data.growth, mask=self.data.mask, fee=fee,
                            alpha=self.alpha, k=self.k if k is None else k)


def _strategy(spec, config):
    k = spec["strategy.rebalance_weeks"]
    return (config["rebalance_weeks"] if k == "tuned" else k,
            config["alpha"] if spec["strategy.alpha"] == "tuned" else 1.)


def _refit(spec, config, seed, index, p):
    training, val = _fold_data(spec, config, index, p)
    x, v = train.standardise_split(training, val)
    model = _model(spec, config, x.shape[-1], seed)
    k, alpha = _strategy(spec, config)
    fee = p["objective"]["kappa_bp"] / 10000
    gamma = p["objective"]["gamma"]
    fit = train.fit(model, _batch(x, training), _batch(v, val), lr=config["lr"],
                    weight_decay=config["weight_decay"], max_updates=p["training"]["max_updates"],
                    patience=p["training"]["patience"], fee=fee, k=k, gamma=gamma, seed=seed)
    policy = Policy(val, train.predict_weights(model, v, val.mask), k, alpha)
    bt = policy.execute(fee)
    training_policy = Policy(training, train.predict_weights(model, x, training.mask), k, alpha)
    stats = dict(val_ce=annual_ce(bt.net, gamma), train_ce=annual_ce(training_policy.execute(fee).net, gamma),
                 val_turnover=float(bt.turnover.mean()), best_update=fit.best_update,
                 stopped_update=fit.stopped_update, flagged_dead=fit.flagged_dead)
    return policy, stats, fit.history, training_policy


def run_fit(step_cfg: dict, champion_spec: dict, config: dict, seed: int, fold_index: int,
            *, final: bool = False) -> dict:
    """One fit (config, seed, fold): validation and train CE, turnover, early-stop step and loss history."""
    if final:
        raise RuntimeError("Test data is accessible only through run_final")
    _, stats, curve, _ = _refit(ladder.resolve_spec(step_cfg, champion_spec), config, seed,
                                fold_index, ladder.protocol())
    return {**stats, "history": curve}


# ---- Worker pool and trial records ----------------------------------------------------------


def _worker_init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _jobs(function, jobs, workers):
    """Return completed work to the parent process, the only results writer."""
    if workers == 1 or len(jobs) <= 1:
        for key, args in jobs.items():
            yield key, function(*args)
        return
    pool_size = min(workers, len(jobs))
    if sys.platform == "win32":
        pool_size = min(61, pool_size)  # Windows wait-handle limit for ProcessPoolExecutor.
    pool = ProcessPoolExecutor(pool_size, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_worker_init)
    try:
        pending = {pool.submit(function, *args): key for key, args in jobs.items()}
        for task in as_completed(pending):
            key = pending.pop(task)
            try:
                result = task.result()
            except Exception as exc:
                for finished in list(pending):
                    if finished.done() and not finished.cancelled() and finished.exception() is None:
                        yield pending.pop(finished), finished.result()
                pool.shutdown(wait=True, cancel_futures=True)
                for finished, other_key in pending.items():
                    if not finished.cancelled() and finished.exception() is None:
                        yield other_key, finished.result()
                raise RuntimeError(f"Worker failed for {key!r}: {exc}") from exc
            yield key, result
    finally:
        # Also reached when the consumer raises, on Ctrl-C or GeneratorExit: never run the queued fits.
        pool.shutdown(wait=True, cancel_futures=True)


TRIAL_COLUMNS = ["step", "stage", "config_id", "config_json", "lr", "weight_decay", "seed", "fold",
                 "val_ce", "train_ce", "val_turnover", "best_update", "stopped_update", "flagged_dead",
                 "git_commit", "git_dirty", "protocol_hash", "timestamp", "seed_replicated"]


def _trials_path(step, dry):
    return (ladder.directory(step, True) if dry else ladder.ROOT / "results") / "trials.csv"


def _check_trials_header(path):
    """Refuse to append to a trials file written with other columns (for example before git_dirty)."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream), None)
    if header is not None and header != TRIAL_COLUMNS:
        raise ValueError(f"{path} has the columns {header}, expected {TRIAL_COLUMNS}. It was written by an "
                         "older version; move it away (or record an amendment and convert it) before resuming.")


def _rows(path, *, repair=True, finite_only=True):
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    if not lines:
        return []
    # Trial records occupy one physical line; JSON escapes embedded newlines.
    partial = not lines[-1].endswith(b"\n")
    if partial:
        lines.pop()
    header = next(csv.reader([lines[0].decode("utf-8")])) if lines else []
    kept = lines[:1]
    rows = []
    for i, line in enumerate(lines[1:], 1):
        values = next(csv.reader([line.decode("utf-8")]))
        if i == len(lines) - 1 and len(values) < len(header):
            partial = True
            break
        row = dict(zip(header, values, strict=True))
        if finite_only and "val_ce" in row and not np.isfinite(float(row["val_ce"] or "nan")):
            continue
        kept.append(line)
        rows.append(row)
    if repair and (partial or len(kept) != len(lines)):
        tmp = path.with_suffix(".repair.tmp")
        tmp.write_bytes(b"".join(kept))
        tmp.replace(path)
        if partial:
            print(f"Warning: dropped the incomplete last trial row in {path}", file=sys.stderr)
    return rows


def _context(step, dry):
    p = ladder.protocol()
    cfg = ladder.step_config(step)
    prior = ladder.predecessor(step, require=False)
    if "patch" in cfg and (prior is None or prior == p["ladder"]["order"][0]):
        raise ladder.LadderError(f"{step} needs a decided model champion")
    parent = ladder.selection(prior) if prior else {"spec": {}, "config": {}}
    spec = ladder.resolve_spec(cfg, parent["spec"])
    if "patch" in cfg:
        ladder.one_change_check(parent["spec"], spec)
        ladder.check_effect(cfg, parent, spec, p)
    nfold = 1 if dry else len(p["folds"]["validation_blocks"])
    seeds = [0] if dry else p["tuning"]["stage2_seeds"]
    return cfg, prior, parent, spec, p, range(nfold), seeds


def _aggregation(rows, config_id, seeds):
    frame = pd.DataFrame([r for r in rows if r["config_id"] == config_id and int(r["seed"]) in seeds])
    medians = frame[["fold", "val_ce", "best_update"]].astype(float).groupby("fold").median()
    return float(medians.val_ce.median()), medians.val_ce.tolist(), medians.best_update.tolist()


def _key(row):
    return row["config_id"], int(row["seed"]), int(row["fold"])


def _curve_path(out, ident, seed, fold):
    return out / "raw/curves" / f"{ident}_s{seed}_f{fold}.csv"


# ---- Selection: stage 1 / stage 2 search, frozen policies, overlay ----------------------------


def _learn(cfg, parent, configs, folds, seeds, p, dry, workers, existing, append, out):
    linear = ladder.resolve_spec(cfg, parent["spec"])["model.kind"] == "linear"
    first = [0] if dry else p["tuning"]["stage1_seeds"]
    (out / "raw/curves").mkdir(parents=True, exist_ok=True)
    metric_keys = ("val_ce", "train_ce", "val_turnover", "best_update", "stopped_update", "flagged_dead")

    def stage(candidates, stage_seeds, number):
        jobs = {}
        by_id = {c["config_id"]: c for c in candidates}
        for ident, config in by_id.items():
            for fold in folds:
                for seed in [first[0]] if linear else stage_seeds:
                    key = (ident, seed, fold)
                    if key not in existing:
                        jobs[key] = (cfg, parent["spec"], config, seed, fold)
        for (ident, seed, fold), result in _jobs(run_fit, jobs, workers):
            result.pop("history").to_csv(_curve_path(out, ident, seed, fold), index=False)
            append(number, by_id[ident], seed, fold, result, False)
        if linear:
            for ident, config in by_id.items():
                for fold in folds:
                    original = existing[ident, first[0], fold]
                    metrics = {key: original[key] for key in metric_keys}
                    source = _curve_path(out, ident, first[0], fold)
                    for seed in stage_seeds:
                        if (ident, seed, fold) not in existing:
                            # A checkout can contain the tracked trials without the ignored raw curves.
                            if source.exists():
                                _curve_path(out, ident, seed, fold).write_bytes(source.read_bytes())
                            append(number, config, seed, fold, metrics, True)

    def ranked(candidates, ranks):
        return sorted(candidates, key=lambda c: -_aggregation(existing.values(), c["config_id"], ranks)[0])

    stage(configs, first, 1)
    shortlist = ranked(configs, first)[:p["tuning"]["shortlist"]]
    stage(shortlist, seeds, 2)
    return ranked(shortlist, seeds)[0]


def _materialize_fold(selected, fold, seeds, p):
    spec, config = selected["spec"], selected["config"]
    if spec["model.kind"] == "equal_weight":
        _, val = _fold_data(spec, config, fold, p)
        equal = Policy(val, val.mask / val.mask.sum(axis=1, keepdims=True))
        return [equal] * len(seeds), None
    targets, updates = [], []
    for s in seeds[:1] if spec["model.kind"] == "linear" else seeds:
        target, stats, curve, _ = _refit(spec, config, s, fold, p)
        targets.append(target)
        updates.append(stats["best_update"])
        if s == seeds[0]:
            first_stats, first_curve = stats, curve
    first_stats["fold_best_update"] = float(np.median(updates))
    if spec["strategy.ensemble"] != 1:
        targets = [replace(targets[0], weights=np.mean([x.weights for x in targets], axis=0))]
    return (targets if len(targets) > 1 else targets * len(seeds)), (first_stats, first_curve)


def materialize(selected, folds, seeds, p, workers=1):
    """Return frozen policies by fold and seed, and the first seed's learning curves."""
    jobs = {f: (selected, f, seeds, p) for f in folds}
    policies, curves = {}, {}
    for fold, (targets, curve) in _jobs(_materialize_fold, jobs, workers):
        policies[fold] = targets
        if curve is not None:
            curves[fold] = curve
    # Workers finish out of order. Concatenated OOS series must stay chronological.
    return {f: policies[f] for f in folds}, curves


def _overlay_fit(parent, group, fold, p, configs):
    """Score the alpha draws on the champion's frozen policy; an ensemble champion is averaged first."""
    spec = parent["spec"]
    fitted = group[:1] if spec["model.kind"] == "linear" else group
    fits = [_refit(spec, parent["config"], s, fold, p) for s in fitted]
    val, stats, _, training = fits[0]
    if spec["strategy.ensemble"] != 1:
        # As in materialize: the early-stop step of an ensemble is the median over its seeds.
        stats = dict(stats, best_update=float(np.median([f[1]["best_update"] for f in fits])))
        val = replace(val, weights=np.mean([f[0].weights for f in fits], axis=0))
        training = replace(training, weights=np.mean([f[3].weights for f in fits], axis=0))
    fee = p["objective"]["kappa_bp"] / 10000
    gamma = p["objective"]["gamma"]
    scored = []
    for c in configs:
        bt = replace(val, alpha=c["alpha"]).execute(fee)
        train_bt = replace(training, alpha=c["alpha"]).execute(fee)
        scored.append((c, dict(stats, val_ce=annual_ce(bt.net, gamma), train_ce=annual_ce(train_bt.net, gamma),
                               val_turnover=float(bt.turnover.mean()))))
    return scored


def _overlay_groups(spec, seeds):
    """Seeds fitted together: all of them for a linear model (identical) or an ensemble, else one each."""
    return [seeds] if spec["model.kind"] == "linear" or spec.get("strategy.ensemble", 1) != 1 else [[s] for s in seeds]


def _overlay_fits(spec, group):
    """Physical refits needed for one group."""
    return 1 if spec["model.kind"] == "linear" else len(group)


# ---- One ladder step, budget and estimate ----------------------------------------------------


def run_step(step: str, *, workers: int, dry_run: bool = False) -> dict:
    """Run one ladder step resumably (search, overlay or ensemble) and write its selection.json."""
    if workers < 1:
        raise ValueError("workers must be positive")
    cfg, prior, parent, spec, p, folds, seeds = _context(step, dry_run)
    out = ladder.directory(step, dry_run)
    path = _trials_path(step, dry_run)
    _check_trials_header(path)
    out.mkdir(parents=True, exist_ok=True)
    rows = _rows(path)
    existing = {_key(r): r for r in rows if r["step"] == step}
    kind = cfg["kind"]
    configs = [{**parent["config"], **c} for c in sample_configs(cfg, p, 2 if dry_run else None)]
    generated = {c["config_id"]: json.dumps(c, sort_keys=True) for c in configs}
    for row in rows:
        if row["step"] != step:
            continue
        ident = row["config_id"]
        expected = generated.get(ident, "<no regenerated configuration>")
        if row["config_json"] != expected:
            raise ResumeMismatch(f"{step} {ident}: stored {row['config_json']}; regenerated {expected}. "
                                 f"Record a dated amendment in docs/DECISIONS.md and delete {step}'s "
                                 f"rows from {path} before resuming.")
    existing = {key: row for key, row in existing.items() if key[1] in seeds and key[2] in folds}
    stamp = dict(**git_stamp(), protocol_hash=protocol_hash(ladder.ROOT / "configs/protocol.yaml"))
    fee = p["objective"]["kappa_bp"] / 10000
    gamma = p["objective"]["gamma"]
    selected = {}
    n_fits = 0
    if kind in ("learn", "overlay"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as stream:
            def append(stage, config, seed, fold, metrics, replicated):
                if not np.isfinite(float(metrics["val_ce"])):
                    raise ValueError(f"Non-finite validation CE for {step} {config['config_id']} seed {seed} fold {fold}")
                row = dict(step=step, stage=stage, config_id=config["config_id"],
                           config_json=json.dumps(config, sort_keys=True), lr=config["lr"],
                           weight_decay=config["weight_decay"], seed=seed, fold=fold, **metrics, **stamp,
                           timestamp=datetime.now(timezone.utc).isoformat(), seed_replicated=replicated)
                writer = csv.DictWriter(stream, fieldnames=TRIAL_COLUMNS)
                if not stream.tell():
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                existing[_key(row)] = row

            if kind == "learn":
                selected = _learn(cfg, parent, configs, folds, seeds, p, dry_run, workers, existing, append, out)
                n_fits = sum(str(r["seed_replicated"]).lower() == "false" for r in existing.values())
            else:
                groups = _overlay_groups(spec, seeds)
                n_fits = len(folds) * sum(_overlay_fits(spec, g) for g in groups)
                jobs = {}
                for f in folds:
                    for group in groups:
                        missing = [c for c in configs if any((c["config_id"], s, f) not in existing for s in group)]
                        if missing:
                            jobs[f, tuple(group)] = (parent, tuple(group), f, p, missing)
                for (f, group), scored in _jobs(_overlay_fit, jobs, workers):
                    for c, stats in scored:
                        for s in group:
                            if (c["config_id"], s, f) not in existing:
                                append(1, c, s, f, stats, s != group[0])
                selected = max(configs, key=lambda c: _aggregation(existing.values(), c["config_id"], seeds)[0])
        score, values, updates = _aggregation(existing.values(), selected["config_id"], seeds)
    else:
        selected = dict(parent["config"]) if kind == "ensemble" else {}
        policies, curves = materialize(dict(spec=spec, config=selected), folds, seeds, p, workers)
        values = [annual_ce(policies[f][0].execute(fee).net, gamma) for f in folds]
        score = float(np.median(values))
        updates = [curves[f][0]["fold_best_update"] for f in folds] if kind == "ensemble" else [0] * len(folds)
        if kind == "ensemble":
            n_fits = len(folds) * (1 if spec["model.kind"] == "linear" else len(seeds))
    count = len({r["config_id"] for r in existing.values()})
    earlier = set(p["ladder"]["order"][:p["ladder"]["order"].index(step)])
    prior_rows = _rows(ladder.ROOT / "results/trials.csv", repair=False) if dry_run else rows
    total = count + len({(r["step"], r["config_id"]) for r in prior_rows if r["step"] in earlier})
    result = dict(step=step, spec=spec, config=selected, score=score, fold_val_ce=values,
                  fold_best_update=updates, early_stop_median=float(np.median(updates)), n_configs_step=count,
                  n_configs_total=total, n_fits=n_fits, champion_before=prior, seeds=seeds,
                  validation_blocks=[p["folds"]["validation_blocks"][f] for f in folds], **stamp)
    if kind == "overlay":
        result["alpha"] = selected["alpha"]
    path = out / "selection.json"
    previous = ladder.selection(step, dry_run) if path.exists() else None
    # The stamps alone never make a selection "changed": a rerun from another commit keeps the old file.
    unchanged = previous is not None and previous == dict(result, git_commit=previous.get("git_commit"),
                                                          git_dirty=previous.get("git_dirty"))
    if unchanged:
        result = previous
    else:
        tmp = out / "selection.json.tmp"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    if dry_run:
        from .evaluate import OUTPUTS, evaluate_step
        if not unchanged or not all((out / name).is_file() for name in OUTPUTS):
            evaluate_step(step, dry_run=True, workers=workers)
    return result


def fit_budget(step, *, dry_run=False):
    """Physical search fits, excluding linear seed copies. No data or timing here."""
    cfg = ladder.step_config(step)
    p = ladder.protocol()
    t = p["tuning"]
    decided = ladder.history()
    refused = (not dry_run and len(decided) and (decided.step == step).any()
               and decided.loc[decided.step == step, "decision"].item() == "not applicable")
    if refused:
        return 0, 0  # refused before tuning: nothing was or will be fitted
    folds = range(1 if dry_run else len(p["folds"]["validation_blocks"]))
    seeds = [0] if dry_run else t["stage2_seeds"]
    prior = ladder.predecessor(step, require=False)
    parent = (ladder.selection(prior)["spec"] if prior and prior != p["ladder"]["order"][0]
              else ladder.step_config(p["ladder"]["root"])["spec"])
    spec = ladder.resolve_spec(cfg, parent)
    linear = spec.get("model.kind") == "linear"
    complete = (ladder.directory(step, dry_run) / "selection.json").exists()
    if cfg["kind"] != "learn":
        groups = _overlay_groups(spec, seeds)
        total = (0 if cfg["kind"] == "benchmark" else
                 len(folds) * sum(_overlay_fits(parent, g) for g in groups) if cfg["kind"] == "overlay"
                 else len(folds) * (1 if linear else len(seeds)))
        done = total if complete else 0
        if cfg["kind"] == "overlay" and not complete:
            rows = {_key(r) for r in _rows(_trials_path(step, dry_run), repair=False) if r["step"] == step}
            configs = sample_configs(cfg, p, 2 if dry_run else None)
            done = sum(_overlay_fits(parent, group) for f in folds for group in groups
                       if all((c["config_id"], s, f) in rows for c in configs for s in group))
        return done, total
    configs = sample_configs(cfg, p, 2 if dry_run else None)
    first = [0] if dry_run else t["stage1_seeds"]
    first_fits = first[:1] if linear else first
    extra = [] if linear else [s for s in seeds if s not in first]
    total = len(folds) * (len(configs) * len(first_fits) + min(len(configs), t["shortlist"]) * len(extra))
    rows = _rows(_trials_path(step, dry_run), repair=False)
    done = len({_key(r) for r in rows if r["step"] == step and r["seed_replicated"].lower() == "false"})
    return done, total


def estimate(step: str, workers: int, *, dry_run: bool = False, rehearse: bool = False,
             resume_final: bool = False) -> dict:
    """Fits still to run and the wall-time estimate from three measured fits on the last fold."""
    if workers < 1:
        raise ValueError("workers must be positive")
    evaluation_refits = 0
    if step == "T":
        from .final_test import check_final_lock
        if not rehearse:
            # Same refusal as run_final: a final LOCK, or an existing LOCK without --resume-final.
            check_final_lock(ladder.directory("final") / "LOCK", resume=resume_final)
        champion, _ = ladder.current_champion() if rehearse else ladder.final_champion()
        p = ladder.protocol()
        if not champion or champion == p["ladder"]["order"][0]:
            raise ladder.LadderError("Final evaluation needs a selected model champion")
        parent = ladder.selection(champion)
        cfg, spec, config = {"spec": parent["spec"]}, {}, parent["config"]
        fees = set(p["evaluation"]["cost_grid_bp"]) | {p["objective"]["kappa_bp"]}
        remaining = len(fees) * len(p["tuning"]["stage2_seeds"])
    else:
        cfg, _, parent, resolved, p, folds, seeds = _context(step, dry_run)
        done, total = fit_budget(step, dry_run=dry_run)
        remaining = total - done
        spec = parent["spec"]
        config = {**parent["config"], **sample_configs(cfg, p, 1)[0]}
        from .evaluate import OUTPUTS
        out = ladder.directory(step, dry_run)
        if not all((out / name).is_file() for name in OUTPUTS):
            for candidate in (resolved, spec):
                kind = candidate.get("model.kind")
                if kind in ("linear", "mlp"):
                    evaluation_refits += len(folds) * (1 if kind == "linear" else len(seeds))
    selection_fits = remaining
    remaining += evaluation_refits
    seconds = 0.
    if remaining:
        last = len(p["folds"]["validation_blocks"]) - 1
        start = perf_counter()
        for _ in range(3):
            run_fit(cfg, spec, config, 0, last)
        seconds = (perf_counter() - start) / 3
    return dict(fits_remaining=remaining, selection_fits_remaining=selection_fits,
                evaluation_refits=evaluation_refits, seconds_per_fit=seconds,
                estimated_wall_seconds=remaining * seconds / workers)
