"""Nested, time-respecting selection, fixed-length outer refits and resumable single-writer trial records.

Targets are the outer folds 0..n-1 and "T" (the final test). Every selection decision for a target uses
only its allowed inner blocks: B_0..B_j for outer fold j, B_0..B_{n-1} and B_T for the final test. The
selected configuration is then refitted on the full outer training window for a fixed number of updates
(chosen on the target's own inner block) and scored once on the outer block, without early stopping there.
"""

import csv
from collections import Counter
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
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from . import experiment, ladder, train
from .backtest import run_backtest
from .data import Dataset, Standardizer, build_calendar, build_dataset, load_daily
from .folds import development_fold, make_folds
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


def _amendments() -> str:
    doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    section = re.search(r"^## Protocol amendments\s*$\n(.*?)(?=^#{1,2} |\Z)", doc, re.M | re.S)
    return section.group(1) if section else ""


def superseded_hashes() -> set[str]:
    """12-character protocol hashes that a later amendment declared superseded ("supersedes `abc...`")."""
    return set(re.findall(r"supersedes\s+`?([0-9a-f]{12})", _amendments()))


def _amendment_names(digest: str) -> bool:
    for line in _amendments().splitlines():
        stamp = re.search(r"\b\d{4}-\d{2}-\d{2}\b", line)
        if stamp and digest[:12] in line:
            try:
                date.fromisoformat(stamp.group())
                return True
            except ValueError:
                pass
    return False


def check_protocol_guard() -> None:
    """Raise unless a dated "Protocol amendments" entry in docs/DECISIONS.md names the current hash.

    This pins the approved baseline from the very first run: an edited protocol or step file is refused
    even before any result exists.
    """
    digest = protocol_hash(ladder.protocol_path())
    if digest[:12] in superseded_hashes():
        raise ProtocolChanged(f"Protocol hash {digest[:12]} was superseded by a later amendment in "
                              "docs/DECISIONS.md: restore the current configs from git.")
    if not _amendment_names(digest):
        raise ProtocolChanged(f"Record a dated Protocol amendments entry containing {digest[:12]} "
                              "in docs/DECISIONS.md before continuing.")


CODE_ROOT = Path(__file__).resolve().parents[2]
# Paths whose uncommitted changes can affect results; results/ and docs/ are written during a run.
RESULT_CODE = ("src", "configs", "run.py", "requirements.txt", "data", "scripts/null_far.py")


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


# ---- Random search space (common random numbers) --------------------------------------------


def _draw(rng, dist):
    kind = dist["dist"]
    if kind == "choice":
        return dist["values"][rng.integers(len(dist["values"]))]
    if kind == "uniform":
        return float(rng.uniform(dist["low"], dist["high"]))
    if kind == "loguniform":
        return float(np.exp(rng.uniform(np.log(dist["low"]), np.log(dist["high"]))))
    raise ValueError(f"Unknown distribution {kind!r}")


def sample_configs(step_cfg: dict, protocol: dict, n: int | None = None) -> list[dict]:
    """A step's deterministic search draws.

    Common random numbers: the shared keys (lr, weight decay) come from a stream seeded only by the
    search seed, so every learning step uses the identical draws; the step's own keys come from a second
    stream seeded by the step number. A ``grid`` search (the overlay alpha) lists its values in order.
    """
    tuning = protocol["tuning"]
    step = step_cfg["step"]
    own = step_cfg.get("search", {})
    grids = {k: v for k, v in own.items() if v["dist"] == "grid"}
    if grids:
        (name, dist), = grids.items()
        values = dist["values"] if n is None else dist["values"][:n]
        return [{"config_id": f"{step}-{i:02d}", name: v} for i, v in enumerate(values)]
    count = tuning["n_configs"] if n is None else n
    common = np.random.default_rng(tuning["search_seed"])
    local = np.random.default_rng([tuning["search_seed"], int(step[1:])])
    shared = tuning["common_search"] if step_cfg["kind"] == "learn" else {}
    zero_l2 = set()
    if protocol.get("version") == 2:
        # Exactly ten of the fifty full-budget draws, with prefix-stable CRNs across steps.
        zero_l2 = set(common.choice(tuning["n_configs"], round(.2 * tuning["n_configs"]), replace=False))
    if step == "L6":
        if any(dist["dist"] != "choice" or not dist["values"] for dist in own.values()):
            raise ValueError("L6 stratified sampling requires non-empty choice distributions")
        cells = list(product(*(dist["values"] for dist in own.values())))
        repeats, extra = divmod(max(tuning["n_configs"], count), len(cells))
        indices = list(range(len(cells))) * repeats + local.choice(len(cells), extra, replace=False).tolist()
        local.shuffle(indices)
    configs = []
    for i in range(count):
        config = {"config_id": f"{step}-{i:02d}"}
        for name, dist in shared.items():
            config[name] = _draw(common, dist)
        if protocol.get("version") == 2 and i in zero_l2:
            config["l2"] = 0.
        if step == "L6":
            config.update(zip(own, cells[indices[i]]))
        else:
            for name, dist in own.items():
                config[name] = _draw(local, dist)
        configs.append(config)
    return configs


def shrinkage_table(protocol: dict) -> pd.DataFrame:
    """Cumulative AdamW shrinkage 1-(1-lr*wd)^n at the corners of the search space."""
    space = protocol["tuning"]["common_search"]
    if protocol.get("version") == 2:
        return pd.DataFrame([dict(optimizer="Adam + explicit L2", lr_low=space["lr"]["low"],
                                 lr_high=space["lr"]["high"], l2_zero_share=.2,
                                 updates=str(space["updates"]["values"]), final_lr_fraction=.05)])
    rows = [(lr, wd, n, -np.expm1(n * np.log1p(-min(lr * wd, 1 - 1e-12))))
            for lr in (space["lr"]["low"], 1e-2, space["lr"]["high"])
            for wd in (space["weight_decay"]["low"], 1e-2, space["weight_decay"]["high"])
            for n in (100, 500, 2000)]
    return pd.DataFrame(rows, columns=["lr", "weight_decay", "updates", "shrinkage"])


# ---- Targets and blocks ---------------------------------------------------------------------


T = "T"


def targets(p: dict) -> list:
    """Outer folds 0..n-1 and the final test T."""
    return [*range(len(p["folds"]["validation_blocks"])), T]


def allowed_blocks(target, p: dict) -> list:
    """Inner blocks a target may use: B_0..B_j for fold j; all B_j and B_T for the final test."""
    n = len(p["folds"]["validation_blocks"])
    return [*range(n), T] if target == T else list(range(int(target) + 1))


def _key_str(target) -> str:
    return str(target)


# ---- Data, features and one fit ---------------------------------------------------------------


def _feature_spec(spec, config, p):
    if spec["model.kind"] == "equal_weight":
        return {}
    ev = p["evaluation"]
    momentum = (ev["momentum_lookbacks_weeks"] if spec["features.momentum"] == "multi"
                else [config["momentum_lookback_weeks"]])
    features = dict(momentum=momentum,
                    vol=[config["vol_window_weeks"]] if spec["features.vol"] == "single" else [],
                    cross_sectional_norm=(config["cross_sectional_norm"] if spec["features.cross_sectional_norm"] == "tuned"
                                          else spec["features.cross_sectional_norm"]),
                    market_state=[ev["market_state_window_weeks"]] if spec["features.market_state"] == "vol_trend" else [])
    if spec.get("features.noise", "none") != "none":  # simulation only (scripts/null_far.py)
        features["noise"] = [int(spec["features.noise"])]
    if p.get("version") == 2:
        if spec.get("features.scaling") == "vol_scaled" and spec["features.momentum"] == "single":
            features["momentum"] = [52 if spec.get("features.skip", 0) else 26]
        elif spec.get("features.skip", 0) and spec["features.momentum"] == "single":
            features["momentum"] = [52]
        features.update(skip_weeks=int(spec.get("features.skip", 0)),
                        vol_scaled=spec.get("features.scaling") == "vol_scaled",
                        volatility_floor=p["evaluation"]["volatility_floor"], volatility_window=26)
    return features


def _start(spec, config, p):
    year = spec.get("data.start_year", int(p["data"]["development_start"][:4]))
    return f"{int(config['train_start_year'] if year == 'tuned' else year):04d}-01-01"


@lru_cache(maxsize=4)
def _daily(root, start):
    daily = load_daily(start=start, root=root)
    return daily, build_calendar(daily.index)


def _with_noise(ds: Dataset, seeds) -> Dataset:
    """Append pure-noise feature columns (simulation of a useless feature)."""
    if not seeds:
        return ds
    columns = [np.random.default_rng(s).standard_normal(ds.X.shape[:2]) for s in seeds]
    X = np.concatenate([ds.X, np.stack(columns, axis=-1)], axis=-1)
    return Dataset(ds.weeks, X, ds.growth, ds.mask, (*ds.feature_names, *(f"noise_{s}" for s in seeds)))


@lru_cache(maxsize=12)
def _dataset(root, start, features):
    daily, calendar = _daily(root, start)
    spec = json.loads(features)
    noise = spec.pop("noise", [])
    return _with_noise(build_dataset(daily, calendar, spec), noise)


def _warmup(spec, config, p):
    """Data start: early enough for the training start and the longest feature window."""
    start = _start(spec, config, p)
    features = _feature_spec(spec, config, p)
    longest = max([1, *features.get("momentum", []), *features.get("vol", []), *features.get("market_state", [])])
    return min(p["data"]["warmup_start"],
               (pd.Timestamp(start) - pd.Timedelta(weeks=longest + 1)).date().isoformat())


def _investable(ds):
    """Drop leading training weeks in which no industry has a complete feature history yet."""
    keep = ds.mask.any(axis=1)
    return ds if keep.all() else ds.slice(np.flatnonzero(keep))


def _fold_of(ds, p, start, block):
    return development_fold(ds.weeks, p, start) if block == T else make_folds(ds.weeks, p, train_start=start)[int(block)]


def _split(spec, config, block, p, part):
    """(training, evaluation) data: inner = inner train / inner block; outer = outer window / outer block."""
    start = _start(spec, config, p)
    features = _feature_spec(spec, config, p)
    ds = _dataset(ladder.ROOT, _warmup(spec, config, p), json.dumps(features, sort_keys=True))
    fold = _fold_of(ds, p, start, block)
    if part == "inner":
        return _investable(ds.slice(fold.inner_train_idx)), ds.slice(fold.inner_idx)
    if block == T:
        raise ValueError("The final test is evaluated only by final_test.run_final")
    return _investable(ds.slice(fold.train_idx)), ds.slice(fold.val_idx)


def feature_effect(step_cfg, parent, challenger_spec, p, seed=0):
    """Largest weight change a feature step can cause in a probe model of the challenger's class.

    The probe has non-zero random parameters. New feature columns are compared against zeroed
    columns; a changed transformation (for example the cross-sectional normalisation) is compared
    against the champion's features. Zero means the step cannot change any portfolio.
    """
    base_config = _parent_configs(parent, p)[0]
    config = {**base_config, **sample_configs(step_cfg, p, 1)[0]}
    new, base = (_split(spec, config, 0, p, "inner")[0] for spec in (challenger_spec, parent["spec"]))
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


def equal_weight(ds: Dataset) -> Policy:
    """1/N over the available industries."""
    return Policy(ds, ds.mask / ds.mask.sum(axis=1, keepdims=True))


def momentum_tercile(ds: Dataset) -> Policy:
    """Report-only benchmark: equal weight in the top third of the available industries by the first feature.

    Built on a dataset whose only feature is raw 26-week momentum; an industry is held when its
    within-week percentile rank exceeds 2/3.
    """
    x = pd.DataFrame(np.where(ds.mask, ds.X[..., 0], np.nan))
    top = (x.rank(axis=1, pct=True) > 2 / 3).to_numpy() & ds.mask
    top[~top.any(axis=1)] = ds.mask[~top.any(axis=1)]
    return Policy(ds, top / top.sum(axis=1, keepdims=True))


def _rebalance(spec, config):
    """Rebalancing frequency k (the only strategy parameter that enters training)."""
    k = spec["strategy.rebalance_weeks"]
    return config["rebalance_weeks"] if k == "tuned" else k


def _strategy(spec, config):
    return (_rebalance(spec, config),
            config["alpha"] if spec["strategy.alpha"] == "tuned" else 1.)


def one_over_n_strategy(spec, config, updates):
    """(k, alpha) of a refit: U = 0 means the 1/N benchmark itself (weekly, alpha 1), else the configured ones."""
    return (1, 1.) if int(updates) == 0 else _strategy(spec, config)


def _series(bt, ds):
    saved = dict(dates=ds.weeks["execution"].to_numpy().astype("datetime64[ns]").astype(np.int64),
                 net=bt.net, gross=bt.gross, turnover=bt.turnover)
    if experiment.v2():
        saved.update(signals=ds.weeks["signal"].to_numpy().astype("datetime64[ns]").astype(np.int64),
                     next_execution=ds.weeks["next execution"].to_numpy().astype("datetime64[ns]").astype(np.int64),
                     target_weights=bt.target_weights, executed_weights=bt.weights,
                     growth=ds.growth, mask=ds.mask)
    return saved


def _ce_stats(policy, fee, gamma):
    bt = policy.execute(fee)
    return dict(ce=annual_ce(bt.net, gamma), turnover=float(bt.turnover.mean())), _series(bt, policy.data)


def _objective(p):
    return p["objective"]["kappa_bp"] / 10000, p["objective"]["gamma"]


def _inner_models(spec, config, seed, block, p):
    """Fit on the inner training window with early stopping on the inner block B_block."""
    training, evaluation = _split(spec, config, block, p, "inner")
    x, v = train.standardise_split(training, evaluation)
    model = _model(spec, config, x.shape[-1], seed)
    k = _rebalance(spec, config)  # the overlay alpha is applied only after training
    fee, gamma = _objective(p)
    if p.get("version") == 2:
        from . import schedule
        fit = schedule.fit(model, _batch(x, training), val=_batch(v, evaluation), lr=config["lr"],
                           l2=config["l2"], updates=int(config["updates"]), fee=fee, k=k, gamma=gamma, seed=seed)
    else:
        fit = train.fit(model, _batch(x, training), _batch(v, evaluation), lr=config["lr"],
                        weight_decay=config["weight_decay"], max_updates=p["training"]["max_updates"],
                        patience=p["training"]["patience"], fee=fee, k=k, gamma=gamma, seed=seed)
    weights = train.predict_weights(model, v, evaluation.mask)
    train_weights = train.predict_weights(model, x, training.mask)
    return fit, evaluation, training, weights, train_weights


def inner_fit(spec, config, seed, block, p):
    """One selection fit: early stopping and score on the inner block (never on an outer block)."""
    fit, evaluation, training, weights, train_weights = _inner_models(spec, config, seed, block, p)
    k, alpha = _strategy(spec, config)
    fee, gamma = _objective(p)
    stats, series = _ce_stats(Policy(evaluation, weights, k, alpha), fee, gamma)
    train_ce = annual_ce(Policy(training, train_weights, k, alpha).execute(fee).net, gamma)
    return dict(stats, train_ce=train_ce, best_update=fit.best_update, stopped_update=fit.stopped_update,
                flagged_dead=fit.flagged_dead, history=fit.history, series=series)


def inner_overlay(spec, config, seeds, block, alphas, p):
    """Overlay selection on an inner block: the champion fitted once per seed, scored for every alpha.

    For an ensemble champion the seed weights are averaged first; otherwise each seed is scored alone.
    Returns {alpha: [stats per seed group]} and the first seed's fit diagnostics.
    """
    fits = [_inner_models(spec, config, s, block, p) for s in seeds]
    k = _rebalance(spec, config)  # the overlay alpha is applied only after training
    fee, gamma = _objective(p)
    evaluation, training = fits[0][1], fits[0][2]
    best = float(np.median([f[0].best_update for f in fits]))
    if spec.get("strategy.ensemble", 1) != 1:
        groups = [(np.mean([f[3] for f in fits], axis=0), np.mean([f[4] for f in fits], axis=0),
                   int(round(best)) == 0)]
    else:
        groups = [(f[3], f[4], f[0].best_update == 0) for f in fits]
    scored = {}
    for alpha in alphas:
        rows = []
        for weights, train_weights, zero_updates in groups:
            policy = equal_weight(evaluation) if zero_updates else Policy(evaluation, weights, k, alpha)
            train_policy = equal_weight(training) if zero_updates else Policy(training, train_weights, k, alpha)
            stats, series = _ce_stats(policy, fee, gamma)
            rows.append(dict(stats, train_ce=annual_ce(train_policy.execute(fee).net, gamma),
                             series=series))
        scored[alpha] = rows
    first = fits[0][0]
    return scored, dict(best_update=best, stopped_update=first.stopped_update, flagged_dead=first.flagged_dead,
                        history=first.history)


def outer_fit(spec, config, seed, fold, updates, p, *, keep_model=False):
    """Refit on the full outer training window for exactly ``updates`` updates and return the frozen policy.

    No early stopping and no use of the outer block during training; ``updates == 0`` is the 1/N policy,
    executed weekly with alpha 1 (exactly the benchmark), whatever k and alpha the configuration carries.
    """
    training, evaluation = _split(spec, config, fold, p, "outer")
    scaler = Standardizer().fit(training.X, training.mask)
    x, v = scaler.transform(training.X), scaler.transform(evaluation.X)
    model = _model(spec, config, x.shape[-1], seed)
    k, alpha = one_over_n_strategy(spec, config, updates)
    fee, gamma = _objective(p)
    if p.get("version") == 2:
        from . import schedule
        if int(updates) != int(config["updates"]):
            raise ValueError("V2 refit must use the selected schedule")
        history = schedule.fit(model, _batch(x, training), lr=config["lr"], l2=config["l2"],
                               updates=int(updates), fee=fee, k=k, gamma=gamma, seed=seed).history
    else:
        history = train.fit_fixed(model, _batch(x, training), lr=config["lr"], weight_decay=config["weight_decay"],
                                  updates=int(updates), fee=fee, k=k, gamma=gamma, seed=seed)
    weights = (equal_weight(evaluation).weights if int(updates) == 0
               else train.predict_weights(model, v, evaluation.mask))
    result = dict(weights=weights, history=history, k=k, alpha=alpha)
    if keep_model:
        result["artifact"] = dict(scaler_mean=scaler.mean, scaler_std=scaler.std,
                                  feature_names=training.feature_names,
                                  training_dates=training.weeks[["signal", "execution", "next execution"]]
                                  .to_numpy().astype("datetime64[ns]").astype(np.int64),
                                  state={n: t.numpy().copy() for n, t in model.state_dict().items()})
    return result


def outer_policy(spec, config, fold, updates, seeds, p, workers=1):
    """Frozen outer policies of one fold, one per seed (linear: one fit), the ensemble averaged."""
    if spec["model.kind"] == "equal_weight":
        _, evaluation = _split(spec, config, fold, p, "outer")
        return [equal_weight(evaluation)] * len(seeds)
    fitted = seeds[:1] if spec["model.kind"] == "linear" else seeds
    jobs = {s: (spec, config, s, fold, updates, p) for s in fitted}
    results = dict(_jobs(outer_fit, jobs, workers))
    _, evaluation = _split(spec, config, fold, p, "outer")
    policies = [Policy(evaluation, results[s]["weights"], results[s]["k"], results[s]["alpha"]) for s in fitted]
    if spec.get("strategy.ensemble", 1) != 1:
        policies = [replace(policies[0], weights=np.mean([q.weights for q in policies], axis=0))]
    return policies * len(seeds) if len(policies) == 1 else policies


def materialize(selected, folds, seeds, p, workers=1):
    """Frozen outer policies by fold and seed for a selection (the champion, a challenger or 1/N)."""
    spec = selected["spec"]
    out = {}
    for f in folds:
        config = selected.get("configs", {}).get(_key_str(f), {})
        updates = selected.get("updates", {}).get(_key_str(f), 0)
        if p.get("version") == 2 and selected.get("step") and spec["model.kind"] != "equal_weight":
            _, ds = _split(spec, config, f, p, "outer")
            fitted = seeds[:1] if spec["model.kind"] == "linear" else seeds
            policies = []
            for s in fitted:
                path = _series_path(ladder.directory(selected["step"], selected.get("dry_run", False)),
                                    "outer", config["config_id"], s, f)
                with np.load(path, allow_pickle=False) as saved:
                    if not np.array_equal(saved["dates"], ds.weeks.execution.to_numpy().astype("datetime64[ns]").astype(np.int64)):
                        raise ResumeMismatch("Saved outer dates differ from the selected dataset")
                    k, alpha = _strategy(spec, config)
                    policies.append(Policy(ds, saved["target_weights"], k, alpha))
            if spec.get("strategy.ensemble", 1) != 1:
                policies = [replace(policies[0], weights=np.mean([q.weights for q in policies], axis=0))]
            out[f] = policies * len(seeds) if len(policies) == 1 else policies
            continue
        out[f] = outer_policy(spec, config, f, updates, seeds, p, workers)
    return out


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


TRIAL_COLUMNS = ["step", "part", "stage", "config_id", "config_json", "lr", "weight_decay", "seed", "block",
                 "ce", "train_ce", "turnover", "best_update", "stopped_update", "updates", "flagged_dead",
                 "git_commit", "git_dirty", "protocol_hash", "timestamp"]


def trial_columns():
    return [*TRIAL_COLUMNS, "l2"] if experiment.v2() else TRIAL_COLUMNS


def _trials_path(step, dry):
    return (ladder.directory(step, True) if dry else ladder.results_root()) / "trials.csv"


def _check_trials_header(path):
    """Refuse to append to a trials file written with other columns (an older version)."""
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream), None)
    if header is not None and header != trial_columns():
        raise ValueError(f"{path} has the columns {header}, expected {trial_columns()}. It was written by an "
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
        if finite_only and "ce" in row and not np.isfinite(float(row["ce"] or "nan")):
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


def _key(row):
    return row["part"], row["config_id"], int(row["seed"]), str(row["block"])


def _curve_path(out, ident, seed, block):
    return out / "raw/curves" / f"{ident}_s{seed}_b{block}.csv"


def _series_path(out, part, ident, seed, block):
    return out / "raw/series" / f"{part}_{ident}_s{seed}_b{block}.npz"


def _save_series(out, part, ident, seed, block, series):
    path = _series_path(out, part, ident, seed, block)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **series)


# ---- Selection --------------------------------------------------------------------------------


def _capacity(config):
    return int(config.get("width", 0)) * int(config.get("depth", 0))


def tie_break(config):
    """Simpler / more shrunk first: lower capacity, higher weight decay, alpha closer to 1, then the id."""
    return (_capacity(config), -float(config.get("l2", config.get("weight_decay", 0.))),
            abs(1. - float(config.get("alpha", 1.))), config["config_id"])


def rank(candidates, score):
    """Order by score (higher first, equal to 12 decimals counts as a tie), then by `tie_break`."""
    return sorted(candidates, key=lambda c: (-round(score(c), 12), tie_break(c)))


def _common_keys(p):
    return set(p["tuning"]["common_search"])


def _parent_configs(parent, p):
    """The parent's configuration per target (a root step has none)."""
    configs = parent.get("configs") or {}
    return {t: {k: v for k, v in configs.get(_key_str(t), {}).items() if k != "config_id"} for t in targets(p)} \
        if configs else {t: {} for t in targets(p)}


def candidates_by_target(step_cfg, parent, p, n=None):
    """Each target's candidates: the parent's configuration for that target merged with every draw.

    The parent's tuned keys are inherited per target; the shared keys (lr, weight decay) are re-drawn.
    A tag in the id distinguishes candidates whose inherited keys differ between targets.
    """
    draws = sample_configs(step_cfg, p, n)
    common = _common_keys(p) if step_cfg["kind"] == "learn" else set()
    parents = _parent_configs(parent, p)
    out = {}
    for t in targets(p):
        inherited = {k: v for k, v in parents[t].items() if k not in common}
        tag = hashlib.sha1(json.dumps(inherited, sort_keys=True).encode()).hexdigest()[:6] if inherited else ""
        out[t] = [{**parents[t], **d, "config_id": d["config_id"] + (f"~{tag}" if tag else "")} for d in draws]
    return out


def _config_json(config):
    return json.dumps(config, sort_keys=True)


def _context(step, dry):
    p = ladder.protocol()
    cfg = ladder.step_config(step)
    prior = ladder.predecessor(step, require=False)
    if "patch" in cfg and (prior is None or prior == p["ladder"]["order"][0]):
        raise ladder.LadderError(f"{step} needs a decided model champion")
    parent = ladder.selection(prior) if prior else {"spec": {}, "configs": {}}
    spec = ladder.resolve_spec(cfg, parent["spec"])
    if "patch" in cfg:
        ladder.one_change_check(parent["spec"], spec)
        ladder.check_effect(cfg, parent, spec, p)
    return cfg, prior, parent, spec, p, _seeds(p, dry, spec)


def _seeds(p, dry, spec):
    stage1 = [0] if dry else p["tuning"]["stage1_seeds"]
    stage2 = [0] if dry else p["tuning"]["stage2_seeds"]
    if spec.get("model.kind") == "linear":  # linear fits do not depend on the seed: fit seed 0 only
        return dict(stage1=stage1[:1], stage2=stage2[:1], outer=stage2[:1], report=stage2)
    return dict(stage1=stage1, stage2=stage2, outer=stage2, report=stage2)


def _folds(p, dry):
    return [0] if dry else list(range(len(p["folds"]["validation_blocks"])))


def _targets_for(p, dry):
    return [0, T] if dry else targets(p)


def _inner_dates(p):
    """Calendar dates of the inner blocks (for the record), computed from the development calendar."""
    _, calendar = _daily(ladder.ROOT, p["data"]["warmup_start"])
    out = {}
    for t in targets(p):
        fold = _fold_of(Dataset(calendar, np.empty((len(calendar), 0, 0)), np.ones((len(calendar), 0)),
                                np.ones((len(calendar), 0), bool), ()), p, p["data"]["development_start"], t)
        weeks = calendar.iloc[fold.inner_idx]
        out[_key_str(t)] = [str(weeks["execution"].iloc[0].date()), str(weeks["next execution"].iloc[-1].date())]
    return out


class _Recorder:
    """Appends trial rows (the parent process is the only writer) and saves curves and weekly series."""

    def __init__(self, step, path, out, existing, stamp):
        self.step, self.path, self.out, self.existing, self.stamp = step, path, out, existing, stamp

    def __call__(self, part, stage, config, seed, block, metrics, *, history=None, series=None):
        if not np.isfinite(float(metrics["ce"])):
            raise ValueError(f"Non-finite CE for {self.step} {config['config_id']} seed {seed} block {block}")
        row = dict(step=self.step, part=part, stage=stage, config_id=config["config_id"],
                   config_json=_config_json(config), lr=config.get("lr", ""), weight_decay=config.get("weight_decay", ""),
                   seed=seed, block=_key_str(block), ce=metrics["ce"], train_ce=metrics.get("train_ce", ""),
                   turnover=metrics.get("turnover", ""), best_update=metrics.get("best_update", ""),
                   stopped_update=metrics.get("stopped_update", ""), updates=metrics.get("updates", ""),
                   flagged_dead=metrics.get("flagged_dead", ""), **self.stamp,
                   timestamp=datetime.now(timezone.utc).isoformat())
        if experiment.v2():
            row.update(l2=config.get("l2", ""), updates=config.get("updates", metrics.get("updates", "")),
                       best_update="", stopped_update="")
        if history is not None:
            path = _curve_path(self.out, config["config_id"], seed, _key_str(block))
            path.parent.mkdir(parents=True, exist_ok=True)
            history.to_csv(path, index=False)
        if series is not None:
            _save_series(self.out, part, config["config_id"], seed, _key_str(block), series)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=trial_columns())
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
        self.existing[_key(row)] = row


def _inner_score(existing, config, blocks, seeds):
    """Mean over the allowed inner blocks of the per-block mean over seeds."""
    values = []
    for b in blocks:
        per_seed = [float(existing["inner", config["config_id"], s, _key_str(b)]["ce"]) for s in seeds]
        values.append(np.mean(per_seed))
    return float(np.mean(values))


def _learn(cfg, parent, spec, p, seeds, dry, workers, existing, record):
    """Stage 1 (all draws), shortlist, stage 2 (more seeds) per target, on the allowed inner blocks only."""
    by_target = candidates_by_target(cfg, parent, p, 2 if dry else None)
    tlist = _targets_for(p, dry)
    blocks = {t: ([0, T] if dry and t == T else [0] if dry else allowed_blocks(t, p)) for t in tlist}

    def run(stage, wanted, stage_seeds):
        jobs = {}
        for t, configs in wanted.items():
            for c in configs:
                for b in blocks[t]:
                    for s in stage_seeds:
                        key = ("inner", c["config_id"], s, _key_str(b))
                        if key not in existing and key not in jobs:
                            jobs[key] = (spec, c, s, b, p)
        for key, result in _jobs(inner_fit, jobs, workers):
            _, ident, s, b = key
            config = jobs[key][1]
            record("inner", stage, config, s, jobs[key][3], result, history=result.pop("history"),
                   series=result.pop("series"))

    run(1, {t: by_target[t] for t in tlist}, seeds["stage1"])
    shortlist = {t: rank(by_target[t], lambda c, t=t: _inner_score(existing, c, blocks[t], seeds["stage1"])
                         )[:p["tuning"]["shortlist"]] for t in tlist}
    run(2, shortlist, seeds["stage2"])
    chosen = {t: rank(shortlist[t], lambda c, t=t: _inner_score(existing, c, blocks[t], seeds["stage2"]))[0]
              for t in tlist}
    if p.get("version") == 2:
        updates = {t: int(chosen[t]["updates"]) for t in tlist}
    else:
        updates = {t: int(round(float(np.median([float(existing["inner", chosen[t]["config_id"], s, _key_str(t)]["best_update"])
                                                 for s in seeds["stage2"]])))) for t in tlist}
    scores = {t: _inner_score(existing, chosen[t], blocks[t], seeds["stage2"]) for t in tlist}
    return chosen, updates, scores


def _overlay_tag(config):
    return hashlib.sha1(_config_json(config).encode()).hexdigest()[:6]


def _overlay(cfg, parent, spec, p, seeds, dry, workers, existing, record):
    """Alpha grid on the champion's inner fits, per target on its allowed inner blocks only."""
    parents = _parent_configs(parent, p)
    grid = sample_configs(cfg, p, 2 if dry else None)
    tlist = _targets_for(p, dry)
    blocks = {t: ([0, T] if dry and t == T else [0] if dry else allowed_blocks(t, p)) for t in tlist}
    ensemble = spec.get("strategy.ensemble", 1) != 1
    linear = spec["model.kind"] == "linear"
    groups = [tuple(seeds["stage2"][:1])] if linear else ([tuple(seeds["stage2"])] if ensemble
                                                         else [(s,) for s in seeds["stage2"]])
    by_target = {}
    for t in tlist:
        tag = _overlay_tag(parents[t])
        by_target[t] = [{**parents[t], "alpha": g["alpha"], "config_id": f"{g['config_id']}~{tag}"} for g in grid]
    jobs, owners = {}, {}
    for t in tlist:
        for b in blocks[t]:
            for group in groups:
                missing = [c for c in by_target[t] if ("inner", c["config_id"], group[0], _key_str(b)) not in existing]
                key = (by_target[t][0]["config_id"].split("~")[1], _key_str(b), group)
                if missing and key not in jobs:
                    jobs[key] = (spec, parents[t], list(group), b, [c["alpha"] for c in by_target[t]], p)
                    owners[key] = (by_target[t], b, group)
    for key, (scored, diag) in _jobs(inner_overlay, jobs, workers):
        configs, b, group = owners[key]
        for c in configs:
            if ("inner", c["config_id"], group[0], _key_str(b)) in existing:
                continue
            row = dict(scored[c["alpha"]][0])
            series = row.pop("series")
            record("inner", 1, c, group[0], b, dict(row, **{k: diag[k] for k in ("best_update", "stopped_update",
                                                                                  "flagged_dead")}),
                   series=series, history=diag["history"])
    first = [g[0] for g in groups]
    chosen = {t: rank(by_target[t], lambda c, t=t: _inner_score(existing, c, blocks[t], first))[0] for t in tlist}
    scores = {t: _inner_score(existing, chosen[t], blocks[t], first) for t in tlist}
    updates = {t: int(parent["updates"][_key_str(t)]) for t in tlist}
    return chosen, updates, scores


def _outer(spec, chosen, updates, p, folds, seeds, workers, existing, record, out):
    """Fixed-length refits on each outer window and one score per outer block (per seed or ensemble)."""
    fee, gamma = _objective(p)
    fitted = seeds["outer"]
    ensemble = spec.get("strategy.ensemble", 1) != 1
    jobs = {}
    for f in folds:
        ens_done = ensemble and ("outer", chosen[f]["config_id"] + "~ens", fitted[0], _key_str(f)) in existing
        for s in fitted:
            if not ens_done and (ensemble or ("outer", chosen[f]["config_id"], s, _key_str(f)) not in existing):
                jobs[(f, s)] = (spec, chosen[f], s, f, updates[f], p)
    results = dict(_jobs(_outer_fit_kept, jobs, workers))
    fold_seed = {}
    for f in folds:
        _, evaluation = _split(spec, chosen[f], f, p, "outer")
        policies = {}
        for s in fitted:
            if (f, s) in results:
                r = results[(f, s)]
                policies[s] = Policy(evaluation, r["weights"], r["k"], r["alpha"])
                _save_winner(out, f, s, spec, chosen[f], updates[f], r)
        if ensemble:
            ident = chosen[f]["config_id"] + "~ens"
            if ("outer", ident, fitted[0], _key_str(f)) not in existing:
                for s, single in policies.items():  # per-seed members, for the record only
                    _save_series(out, "outer", chosen[f]["config_id"], s, _key_str(f), _ce_stats(single, fee, gamma)[1])
                policy = replace(next(iter(policies.values())),
                                 weights=np.mean([q.weights for q in policies.values()], axis=0))
                stats, series = _ce_stats(policy, fee, gamma)
                record("outer", 0, {**chosen[f], "config_id": ident}, fitted[0], f,
                       dict(stats, updates=updates[f]), series=series)
            fold_seed[f] = [float(existing["outer", ident, fitted[0], _key_str(f)]["ce"])] * len(seeds["report"])
            continue
        for s, policy in policies.items():
            stats, series = _ce_stats(policy, fee, gamma)
            record("outer", 0, chosen[f], s, f, dict(stats, updates=updates[f]), series=series)
        values = [float(existing["outer", chosen[f]["config_id"], s, _key_str(f)]["ce"]) for s in fitted]
        fold_seed[f] = values * len(seeds["report"]) if len(values) == 1 else values
    return fold_seed


def _outer_fit_kept(*args):
    return outer_fit(*args, keep_model=True)


def _save_winner(out, fold, seed, spec, config, updates, result):
    if "artifact" not in result:
        return
    path = out / "raw/winners" / f"fold{fold}_s{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    art = result["artifact"]
    meta = dict(spec=spec, config=config, updates=int(updates))
    extra = {}
    if experiment.v2():
        meta.update(seed=seed, feature_names=art["feature_names"],
                    features=_feature_spec(spec, config, ladder.protocol()))
        extra["training_dates"] = art["training_dates"]
    np.savez_compressed(path, scaler_mean=art["scaler_mean"], scaler_std=art["scaler_std"],
                        **extra,
                        **{f"state.{k}": v for k, v in art["state"].items()},
                        meta=np.array(json.dumps(meta)))
    if experiment.v2():
        result["history"].to_csv(path.with_suffix(".csv"), index=False)


def run_step(step: str, *, workers: int, dry_run: bool = False) -> dict:
    """Run one ladder step resumably and write its selection.json (outer scores for the ladder decision)."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if not dry_run:  # also when called directly, not through run.py
        from . import manifest
        if not experiment.dry_chain():
            manifest.gate()
        decided = ladder.history()
        if len(decided) and (decided.step == step).any():
            raise ladder.LadderError(
                f"{step} is already decided ({decided.loc[decided.step == step, 'decision'].item()}): a decided step "
                f"is never re-run. To redo it, record a dated amendment and remove its row from results/ladder.csv.")
    cfg, prior, parent, spec, p, seeds = _context(step, dry_run)
    out = ladder.directory(step, dry_run)
    path = _trials_path(step, dry_run)
    _check_trials_header(path)
    out.mkdir(parents=True, exist_ok=True)
    rows = _rows(path)
    existing = {_key(r): r for r in rows if r["step"] == step}
    kind = cfg["kind"]
    folds = _folds(p, dry_run)
    stamp = dict(**git_stamp(), protocol_hash=protocol_hash(ladder.protocol_path()))
    record = _Recorder(step, path, out, existing, stamp)
    if kind in ("learn", "overlay"):
        expected = {}
        source = candidates_by_target(cfg, parent, p, 2 if dry_run else None) if kind == "learn" else None
        if kind == "learn":
            expected = {c["config_id"]: _config_json(c) for cs in source.values() for c in cs}
        for row in rows:
            if row["step"] != step or row["part"] != "inner" or kind != "learn":
                continue
            regenerated = expected.get(row["config_id"], "<no regenerated configuration>")
            if row["config_json"] != regenerated:
                raise ResumeMismatch(f"{step} {row['config_id']}: stored {row['config_json']}; regenerated "
                                     f"{regenerated}. Record a dated amendment in docs/DECISIONS.md and delete "
                                     f"{step}'s rows from {path} before resuming.")
        search = _learn if kind == "learn" else _overlay
        chosen, updates, inner_scores = search(cfg, parent, spec, p, seeds, dry_run, workers, existing, record)
    elif kind == "ensemble":
        chosen = {t: dict(_parent_configs(parent, p)[t], config_id=parent["configs"][_key_str(t)]["config_id"])
                  for t in _targets_for(p, dry_run)}
        updates = {t: int(parent["updates"][_key_str(t)]) for t in _targets_for(p, dry_run)}
        inner_scores = {}
    else:
        chosen = {t: {"config_id": "1/N"} for t in _targets_for(p, dry_run)}
        updates = {t: 0 for t in _targets_for(p, dry_run)}
        inner_scores = {}
    for row in rows:
        if row["step"] == step and row["part"] == "outer":
            f = int(row["block"])
            if f not in chosen:
                continue
            ident = chosen[f]["config_id"]
            stored = {k: v for k, v in json.loads(row["config_json"] or "{}").items() if k != "config_id"}
            selected = {k: v for k, v in chosen[f].items() if k != "config_id"}
            if (row["config_id"] not in (ident, ident + "~ens") or stored != selected
                    or str(row["updates"]) != str(int(updates[f]))):
                raise ResumeMismatch(f"{step} outer fold {f}: stored {row['config_id']} with U={row['updates']}, "
                                     f"selected {ident} with U={updates[f]}. Record a dated amendment and delete "
                                     f"{step}'s rows from {path} before resuming.")
    if kind == "benchmark":
        fee, gamma = _objective(p)
        fold_seed = {f: [_ce_stats(outer_policy(spec, {}, f, 0, [0], p)[0], fee, gamma)[0]["ce"]]
                     * len(seeds["report"]) for f in folds}
    else:
        fold_seed = _outer(spec, chosen, updates, p, folds, seeds, workers, existing, record, out)
    fold_ce = [float(np.mean(fold_seed[f])) for f in folds]
    inner_rows = {r["config_id"] for k, r in existing.items() if k[0] == "inner"}
    base_draws = {ident.split("~", 1)[0] for ident in inner_rows}
    n_fits = fit_budget(step, dry_run=dry_run, parent=parent, recorded=True)[0]  # physical fits (alphas are free)
    earlier = set(p["ladder"]["order"][:p["ladder"]["order"].index(step)])
    prior_rows = _rows(ladder.results_root() / "trials.csv", repair=False) if dry_run else rows
    total = len(base_draws) + len({(r["step"], r["config_id"].split("~", 1)[0]) for r in prior_rows
                                   if r["step"] in earlier and r.get("part") == "inner"})
    result = dict(step=step, spec=spec,
                  configs={_key_str(t): c for t, c in chosen.items()},
                  updates={_key_str(t): int(u) for t, u in updates.items()},
                  inner_scores={_key_str(t): float(v) for t, v in inner_scores.items()},
                  config=chosen[T],
                  fold_seed_ce=[[float(v) for v in fold_seed[f]] for f in folds],
                  fold_val_ce=fold_ce, score=float(np.mean(fold_ce)), median=float(np.median(fold_ce)),
                  min=float(np.min(fold_ce)), max=float(np.max(fold_ce)),
                  fold_is_1N=[bool(updates[f] == 0) for f in folds],
                  n_candidates=len(inner_rows), n_configs_step=len(base_draws), n_configs_total=total, n_fits=n_fits,
                  champion_before=prior, seeds=seeds["report"],
                  validation_blocks=[p["folds"]["validation_blocks"][f] for f in folds],
                  inner_blocks=_inner_dates(p), **stamp)
    if kind == "overlay":
        result["alpha"] = {_key_str(t): float(c["alpha"]) for t, c in chosen.items()}
    if experiment.v2():
        result.update(dry_run=dry_run, miniature_protocol=experiment.dry_chain())
    target = out / "selection.json"
    previous = ladder.selection(step, dry_run, verify=False) if target.exists() else None
    # The stamps alone never make a selection "changed": a rerun from another commit keeps the old file.
    unchanged = previous is not None and previous == dict(result, git_commit=previous.get("git_commit"),
                                                          git_dirty=previous.get("git_dirty"))
    if unchanged:
        result = previous
    else:
        tmp = out / "selection.json.tmp"
        # Bytes with LF line ends: the digest recorded in ladder.csv must not depend on the platform.
        tmp.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        tmp.replace(target)
    if dry_run:
        from .evaluate import OUTPUTS, evaluate_step
        if not unchanged or not all((out / name).is_file() for name in OUTPUTS):
            evaluate_step(step, dry_run=True, workers=workers)
    return result


# ---- Budget and estimate ----------------------------------------------------------------------


def stand_in_parent(step, p):
    """For an undecided chain: assume every earlier step was kept, each with its first draw as config."""
    order = p["ladder"]["order"]
    spec, config = {}, {}
    for s in order[1:order.index(step)]:
        cfg = ladder.step_config(s)
        spec = ladder.resolve_spec(cfg, spec)
        draw = sample_configs(cfg, p, 1)[0]
        config.update({k: v for k, v in draw.items() if k != "config_id"})
    config["config_id"] = "stand-in"
    return dict(spec=spec, configs={_key_str(t): config for t in targets(p)},
                updates={_key_str(t): 100 for t in targets(p)})


def fit_budget(step, *, dry_run=False, parent=None, recorded=False):
    """(done, total) physical fits: inner selection fits (stage 2 as an upper bound) plus outer refits.

    A completed step reports done = total (stage 2 is an upper bound); ``recorded=True`` returns the fits
    actually recorded instead (``n_fits`` in selection.json).
    """
    cfg = ladder.step_config(step)
    p = ladder.protocol()
    decided = ladder.history()
    refused = (not dry_run and len(decided) and (decided.step == step).any()
               and decided.loc[decided.step == step, "decision"].item() == "not applicable")
    if refused:
        return 0, 0  # refused before tuning: nothing was or will be fitted
    if parent is None:
        prior = ladder.predecessor(step, require=False)
        if prior and prior != p["ladder"]["order"][0]:
            parent = ladder.selection(prior)
        elif cfg["kind"] == "benchmark" or "spec" in cfg:
            parent = {"spec": {}, "configs": {}}
        else:
            parent = stand_in_parent(step, p)
    spec = ladder.resolve_spec(cfg, parent["spec"])
    seeds = _seeds(p, dry_run, spec)
    tlist = _targets_for(p, dry_run)
    blocks = {t: ([0, T] if dry_run and t == T else [0] if dry_run else allowed_blocks(t, p)) for t in tlist}
    folds = _folds(p, dry_run)
    outer = 0 if cfg["kind"] == "benchmark" else len(folds) * len(seeds["outer"])
    if cfg["kind"] == "learn":
        by_target = candidates_by_target(cfg, parent, p, 2 if dry_run else None)
        stage1 = {(c["config_id"], s, _key_str(b)) for t in tlist for c in by_target[t] for b in blocks[t]
                  for s in seeds["stage1"]}
        extra = [s for s in seeds["stage2"] if s not in seeds["stage1"]]
        stage2 = sum(min(p["tuning"]["shortlist"], len(by_target[t])) * len(blocks[t]) * len(extra) for t in tlist)
        inner = len(stage1) + stage2
    elif cfg["kind"] == "overlay":
        # One physical fit per seed for each distinct (champion configuration, inner block); alpha is free.
        parents = _parent_configs(parent, p)
        tags = {t: _overlay_tag(parents[t]) for t in tlist}
        inner = len({(tags[t], _key_str(b)) for t in tlist for b in blocks[t]}) * len(seeds["stage2"])
    else:
        inner = 0
    total = inner + outer
    rows = [r for r in _rows(_trials_path(step, dry_run), repair=False) if r["step"] == step]
    if cfg["kind"] == "overlay":
        # An ensemble records one row per (configuration, block) for all its seeds; otherwise one per seed.
        per_row = len(seeds["stage2"]) if spec.get("strategy.ensemble", 1) != 1 else 1
        # A physical fit is done only when every alpha row of its group is recorded (else _overlay refits it).
        alphas = len(sample_configs(cfg, p, 2 if dry_run else None))
        groups = Counter((r["config_id"].split("~")[-1], r["block"], r["seed"])
                         for r in {_key(r): r for r in rows if r["part"] == "inner"}.values())
        done = sum(1 for n in groups.values() if n >= alphas) * per_row
    else:
        done = len({_key(r) for r in rows if r["part"] == "inner"})
    # An ensemble outer row stands for all its seeds' refits.
    done += sum(len(seeds["outer"]) if r["config_id"].endswith("~ens") else 1
                for r in {_key(r): r for r in rows if r["part"] == "outer"}.values())
    complete = (ladder.directory(step, dry_run) / "selection.json").exists()
    return (done if recorded else total if complete else min(done, total)), total


def estimate(step: str, workers: int, *, dry_run: bool = False, rehearse: bool = False,
             resume_final: bool = False) -> dict:
    """Fits still to run and the wall-time estimate from three measured inner fits on the last inner block."""
    if workers < 1:
        raise ValueError("workers must be positive")
    p = ladder.protocol()
    evaluation_refits = 0
    stand_in = False
    if step == "T":
        from .final_test import check_final_lock
        if not rehearse:
            # Same refusal as run_final: a final LOCK, or an existing LOCK without --resume-final; a resumed
            # LOCK must belong to this champion, selection and manifest before anything else runs.
            from .final_test import _check_identity, identity
            record = check_final_lock(ladder.directory("final") / "LOCK", resume=resume_final)
            if resume_final:
                _check_identity(record, identity(*ladder.final_champion()))
        champion, _ = ladder.current_champion() if rehearse else ladder.final_champion()
        if not champion or champion == p["ladder"]["order"][0]:
            raise ladder.LadderError("Final evaluation needs a selected model champion")
        parent = ladder.selection(champion)
        # Same target, U and seeds as final_test.preflight: the rehearsal uses the last outer fold.
        target = str(len(p["folds"]["validation_blocks"]) - 1) if rehearse else T
        spec, config = parent["spec"], parent["configs"][target]
        seeds = p["tuning"]["stage2_seeds"][:1] if spec["model.kind"] == "linear" else p["tuning"]["stage2_seeds"]
        fees = set(p["evaluation"]["cost_grid_bp"]) | {p["objective"]["kappa_bp"]}
        remaining = 0 if int(parent["updates"][target]) == 0 else len(fees) * len(seeds)  # U = 0: nothing trained
    else:
        rows = ladder.history() if not dry_run else None
        if rows is not None and len(rows) and (rows.step == step).any():
            if rows.loc[rows.step == step, "decision"].iloc[0] in ("root", "kept", "reverted"):
                ladder.selection(step)
            return dict(fits_remaining=0, selection_fits_remaining=0, evaluation_refits=0,
                        seconds_per_fit=0, estimated_wall_seconds=0, stand_in=False)
        cfg = ladder.step_config(step)
        prior = ladder.predecessor(step, require=False)
        undecided = "patch" in cfg and (prior is None or prior == p["ladder"]["order"][0])
        if undecided:
            stand_in = True
            parent = stand_in_parent(step, p)
            spec = ladder.resolve_spec(cfg, parent["spec"])
            ladder.check_effect(cfg, parent, spec, p)
        else:
            cfg, _, parent, spec, p, _ = _context(step, dry_run)
        done, total = fit_budget(step, dry_run=dry_run, parent=parent)
        remaining = total - done
        config = {**(_parent_configs(parent, p)[0] if parent.get("configs") else {}), **sample_configs(cfg, p, 1)[0]}
        from .evaluate import OUTPUTS
        out = ladder.directory(step, dry_run)
        if p.get("version") != 2 and not all((out / name).is_file() for name in OUTPUTS):
            for candidate in (spec, parent["spec"]):
                kind = candidate.get("model.kind")
                if kind in ("linear", "mlp"):
                    evaluation_refits += len(_folds(p, dry_run)) * len(_seeds(p, dry_run, candidate)["outer"])
    selection_fits = remaining
    remaining += evaluation_refits
    seconds = 0.
    if remaining and spec.get("model.kind") in ("linear", "mlp"):
        last = len(p["folds"]["validation_blocks"]) - 1
        start = perf_counter()
        timed_config = dict(config)
        multiplier = 1.
        if p.get("version") == 2:
            timed_config["updates"] = 100
            multiplier = float(np.mean([c["updates"] for c in sample_configs(
                dict(step="L1", kind="learn", search={}), p)])) / 100
        for _ in range(3):
            inner_fit(spec, timed_config, 0, last, p)
        seconds = (perf_counter() - start) / 3 * multiplier
    return dict(fits_remaining=remaining, selection_fits_remaining=selection_fits,
                evaluation_refits=evaluation_refits, seconds_per_fit=seconds,
                estimated_wall_seconds=remaining * seconds / workers, stand_in=stand_in)
