"""Scale of the shrinkage penalty on the inner TRAINING weeks (D-113; data up to 1979 only).

For A1 at the selected rho = 0 recipe: training objective of the fitted weights and of 1/N, the
penalty of the fit, and rho0 = (L(1/N) - L(fit)) / P, the rho at which the penalised training
loss of the fit equals the one of 1/N. No validation week is evaluated.

    uv run python scripts/study5_rho_scale.py [--jobs N]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aatc.study5 import losses  # noqa: E402
from aatc.study5.config import load_config  # noqa: E402
from aatc.study5.tasks import _fit_allocator, context  # noqa: E402
from aatc.study5.trainer import Recipe, predict_weights  # noqa: E402
from aatc.study5.units import UnitStore  # noqa: E402

RUN = ROOT / "results/study5/runs/tuning"
CHECKPOINTS = (100, 200, 400, 800)


def _boundary_module() -> object:
    spec = importlib.util.spec_from_file_location(
        "boundary_diagnosis", ROOT / "scripts/study5_boundary_diagnosis.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rho0(gap: float, penalty: float) -> float:
    """Break-even rho of one fit: training gain over penalty (nan if there is no gain)."""
    return gap / penalty if penalty > 0 and gap > 0 else float("nan")


def one_seed(recipe: Recipe, seed: int) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = context(str(ROOT), phase="tuning")
    config = ctx.config
    fold = ctx.folds["tuning"][0]
    af = _fit_allocator(ctx, "A1", fold.train_rows, fold.eval_rows, recipe, seed, CHECKPOINTS)
    kappa = config.loss.kappa_bps / 10000
    lam, eps = config.loss.lambda_, config.training.smooth_abs_eps
    batch = af.train

    def objective(weights: torch.Tensor) -> tuple[float, float, float]:
        net = ctx.simulator(weights, batch.ret, kappa, eps).net_returns
        return (
            float(losses.mean_variance_loss(net, lam)),
            float(net.mean()),
            float(net.var(unbiased=True)),
        )

    equal = batch.mask.to(torch.float64) / batch.mask.sum(dim=-1, keepdim=True)
    base, base_mean, base_var = objective(equal)
    rows = {}
    for epoch in CHECKPOINTS:
        with torch.no_grad():
            weights = predict_weights(af.spec, af.states[epoch], batch.x, batch.mask)
            fit, mean, var = objective(weights)
            penalty = float(losses.shrinkage_penalty(weights, batch.mask))
        rows[str(epoch)] = {
            "loss": fit,
            "gap": base - fit,
            "mean_return": mean,
            "variance": var,
            "penalty": penalty,
            "rho0": rho0(base - fit, penalty),
        }
    return {
        "seed": seed,
        "n_train_weeks": int(batch.mask.shape[0]),
        "equal": {"loss": base, "mean_return": base_mean, "variance": base_var},
        "checkpoints": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    config = load_config(ROOT / "configs/study5.yaml")
    recipe, _ = _boundary_module().selection("A1", config, UnitStore(RUN))  # type: ignore[attr-defined]
    recipe = Recipe(recipe.lr, recipe.weight_decay, 800)
    runs = Parallel(n_jobs=args.jobs, backend="loky")(
        delayed(one_seed)(recipe, seed) for seed in config.training.tuning_seeds
    )
    summary = {}
    for epoch in CHECKPOINTS:
        keys = ("loss", "gap", "mean_return", "variance", "penalty", "rho0")
        summary[str(epoch)] = {
            k: float(np.mean([r["checkpoints"][str(epoch)][k] for r in runs])) for k in keys
        }
    result = {
        "recipe": {"lr": recipe.lr, "weight_decay": recipe.weight_decay, "epochs": 800},
        "seeds": runs,
        "seed_mean": summary,
        "equal_weight_loss": float(np.mean([r["equal"]["loss"] for r in runs])),
    }
    path = ROOT / "results/study5/diagnostics/rho_scale/rho_scale.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result["seed_mean"], indent=2, sort_keys=True) + "\n")
    sys.stdout.write(f"equal weight training loss: {result['equal_weight_loss']:.8f}\n")
    for r in runs:
        final = r["checkpoints"]["800"]
        sys.stdout.write(f"seed {r['seed']}: rho0 at 800 = {final['rho0']:.6g}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
