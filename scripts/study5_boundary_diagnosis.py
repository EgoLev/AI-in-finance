"""Diagnose allocator checkpoint boundaries using tuning data only.

Usage: python scripts/study5_boundary_diagnosis.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aatc.study5.config import load_config  # noqa: E402
from aatc.study5.inference import bootstrap_indices, ceq_np  # noqa: E402
from aatc.study5.tasks import ALLOCATOR_TASKS, _fit_allocator, context, tuning_size  # noqa: E402
from aatc.study5.trainer import Recipe, predict_weights, select_recipe  # noqa: E402
from aatc.study5.tuning import tuning_units  # noqa: E402
from aatc.study5.units import Unit, UnitStore  # noqa: E402
from aatc.walkforward import repository_state  # noqa: E402

RUN = ROOT / "results/study5/runs/tuning"
EPOCHS = (0, 50, 100, 200, 400, 800)


def movement(weights: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Return mean weekly L1 distance per seed."""
    target = masks / masks.sum(axis=-1, keepdims=True)
    return np.abs(weights - target).sum(axis=-1).mean(axis=-1)


def verdict(ratio: float) -> str:
    """Pre-registered rule (D-109): extend the epoch grid only if the ratio is at least 1."""
    return "extend" if ratio >= 1.0 else "plateau"


def diagnosis(returns: np.ndarray, indices: np.ndarray, lam: float, annualization: float) -> dict:
    """Compare paired seed paths at epochs 400 and 800."""
    losses = -ceq_np(returns, lam, annualization)
    improvement = float((losses[:, 0] - losses[:, 1]).mean())
    sampled = -ceq_np(returns[:, :, indices], lam, annualization)
    delta = (sampled[:, 0] - sampled[:, 1]).mean(axis=0)
    se = float(np.std(delta, ddof=1))
    if se == 0:
        raise ValueError("bootstrap standard error is zero; ratio is undefined")
    ratio = improvement / se
    return {
        "improvement": improvement,
        "se": se,
        "ratio": ratio,
        "verdict": verdict(ratio),
    }


def selection(task: str, config: object, store: UnitStore) -> tuple[Recipe, dict]:
    sums: dict = defaultdict(list)
    epochs = np.asarray(sorted(config.training.epochs_grid))
    for unit in tuning_units(config, (task,)):
        if not store.done(unit):
            raise ValueError(f"missing tuning unit: {unit.unit_id}")
        arrays, meta = store.read(unit)
        if not np.array_equal(arrays["epochs"], epochs):
            raise ValueError(f"unexpected checkpoints in {unit.unit_id}")
        for epoch, value in zip(epochs.tolist(), arrays["validation"].tolist(), strict=True):
            sums[(meta["lr"], meta["weight_decay"], epoch)].append(value)
    table = {key: sum(values) / len(values) for key, values in sums.items()}
    recipe, _ = select_recipe(table)
    return recipe, {str(e): table[(recipe.lr, recipe.weight_decay, int(e))] for e in epochs}


def train(task: str, recipe: Recipe, seed: int) -> tuple:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = context(str(ROOT), phase="tuning")
    fold = ctx.folds["tuning"][0]
    af = _fit_allocator(ctx, task, fold.train_rows, fold.eval_rows, recipe, seed, EPOCHS)
    returns, weights = [], []
    for epoch in EPOCHS:
        w = predict_weights(af.spec, af.states[epoch], af.evaluation.x, af.evaluation.mask)
        with torch.no_grad():
            r = ctx.simulator(w, af.evaluation.ret, ctx.config.loss.kappa_bps / 10000, None)
        returns.append(r.net_returns.numpy())
        weights.append(w.numpy())
    return seed, np.asarray(returns), np.asarray(weights), af.evaluation.mask.numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["A1", "M1", "M2", "M4", "M5b"],
        choices=[t for t in ALLOCATOR_TASKS if t != "A1S"],
    )
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.tasks)) != len(args.tasks):
        parser.error("jobs must be positive and tasks must be unique")
    config = load_config(ROOT / "configs/study5.yaml")
    store = UnitStore(RUN)
    selected = {task: selection(task, config, store) for task in args.tasks}
    f_recipe, f_losses = selection("F1", config, store)
    jobs = [
        (task, Recipe(recipe.lr, recipe.weight_decay, 800), seed)
        for task, (recipe, _) in selected.items()
        if recipe.epochs == 800
        for seed in config.training.tuning_seeds
    ]
    trained = Parallel(n_jobs=args.jobs, backend="loky")(
        delayed(train)(task, recipe, seed) for task, recipe, seed in jobs
    )
    grouped: dict = defaultdict(list)
    for (task, recipe, seed), (_, returns, weights, mask) in zip(jobs, trained, strict=True):
        unit = Unit(
            task,
            config.split.tuning.validation_first_year,
            tuning_size(recipe.lr, recipe.weight_decay),
            seed,
        )
        stored, _ = store.read(unit)
        losses = -ceq_np(returns, config.loss.lambda_, config.calendar.annualization)
        for i, epoch in enumerate(EPOCHS[1:], 1):
            if not np.isclose(losses[i], stored["validation"][i - 1], rtol=1e-9, atol=0):
                sys.stdout.write(
                    f"Mismatch: {unit.unit_id}, epoch {epoch}: {losses[i]} != "
                    f"{stored['validation'][i - 1]}\n"
                )
                return 2
        grouped[task].append((seed, returns, weights, mask, losses))
    bootstrap = config.inference.bootstrap
    output: dict = {
        "git_sha": repository_state()[0],
        "config_hash": json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))[
            "config_hash"
        ],
        "f1_outside_rule": {"recipe": asdict(f_recipe), "mean_losses": f_losses},
        "tasks": {},
    }
    for task, (recipe, _) in selected.items():
        result: dict = {"recipe": asdict(recipe)}
        if recipe.epochs != 800:
            result["verdict"] = "not-at-boundary"
        else:
            rows = grouped[task]
            returns = np.stack([row[1] for row in rows])
            losses = np.stack([row[4] for row in rows])
            n = returns.shape[-1]
            indices = bootstrap_indices(n, bootstrap.draws, bootstrap.mean_block, bootstrap.seed)
            result.update(
                diagnosis(
                    returns[:, [4, 5], :],
                    indices,
                    config.loss.lambda_,
                    config.calendar.annualization,
                )
            )
            result.update(
                {
                    "n_weeks": n,
                    "draws": bootstrap.draws,
                    "seed": bootstrap.seed,
                    "mean_block": bootstrap.mean_block,
                    "per_seed_losses": {
                        str(row[0]): dict(zip(map(str, EPOCHS), row[4].tolist(), strict=True))
                        for row in rows
                    },
                    "mean_losses": dict(
                        zip(map(str, EPOCHS), losses.mean(axis=0).tolist(), strict=True)
                    ),
                }
            )
            result["l1_distances"] = {}
            for i in (0, 4, 5):
                vals = movement(
                    np.stack([row[2][i] for row in rows]), np.stack([row[3] for row in rows])
                )
                result["l1_distances"][str(EPOCHS[i])] = {
                    "mean": float(vals.mean()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "per_seed": dict(
                        zip((str(row[0]) for row in rows), vals.tolist(), strict=True)
                    ),
                }
        output["tasks"][task] = result
        sys.stdout.write(f"{task}: {json.dumps(result, sort_keys=True)}\n")
    sys.stdout.write(
        f"F1 (outside rule): {json.dumps(output['f1_outside_rule'], sort_keys=True)}\n"
    )
    path = ROOT / "results/study5/diagnostics/boundary/boundary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
