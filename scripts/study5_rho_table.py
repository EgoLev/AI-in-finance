"""Read-only: A1 rho table with paired-bootstrap SE vs 1/N and L1 from 1/N (tuning data <= 1989).

Usage: python scripts/study5_rho_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "src"))

from aatc.study5.config import load_config  # noqa: E402
from aatc.study5.inference import bootstrap_indices, ceq_np  # noqa: E402
from aatc.study5.tasks import _fit_allocator, context  # noqa: E402
from aatc.study5.trainer import Recipe, predict_weights  # noqa: E402
from aatc.study5.tuning import summarise  # noqa: E402


def train(rho: float, lr: float, wd: float, epochs: int, seed: int):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx = context(str(ROOT), phase="tuning")
    fold = ctx.folds["tuning"][0]
    cps = (0, epochs)
    af = _fit_allocator(
        ctx, "A1", fold.train_rows, fold.eval_rows, Recipe(lr, wd, epochs, rho), seed, cps
    )
    out = []
    for e in cps:
        w = predict_weights(af.spec, af.states[e], af.evaluation.x, af.evaluation.mask)
        with torch.no_grad():
            r = ctx.simulator(w, af.evaluation.ret, ctx.config.loss.kappa_bps / 10000, None)
        out.append((r.net_returns.numpy(), w.numpy()))
    mask = af.evaluation.mask.numpy()
    return rho, seed, out[0][0], out[1][0], out[1][1], mask


def main() -> None:
    config = load_config(ROOT / "configs/study5.yaml")
    table = summarise(ROOT / "results/study5/runs/tuning", config)["rho_table"]
    lam, ann = config.loss.lambda_, config.calendar.annualization
    seeds = config.training.tuning_seeds
    jobs = [
        (r, row["lr"], row["weight_decay"], int(row["epochs"]), s)
        for r, row in table.items()
        for s in seeds
    ]
    res = Parallel(n_jobs=6, backend="loky")(delayed(train)(*j) for j in jobs)
    b = config.inference.bootstrap
    out = {}
    base = np.stack([x[3] for x in res if x[0] == 0.0])  # rho = 0 selected recipe, per seed
    for rho, row in table.items():
        rs = [x for x in res if x[0] == rho]
        r0 = np.stack([x[2] for x in rs])  # 1/N path per seed
        r1 = np.stack([x[3] for x in rs])
        n = r1.shape[-1]
        idx = bootstrap_indices(n, b.draws, b.mean_block, b.seed)
        loss1 = -ceq_np(r1, lam, ann)
        loss0 = -ceq_np(r0, lam, ann)
        stored = float(row["value"])
        diff_stored = abs(loss1.mean() - stored)
        s1 = -ceq_np(r1[:, idx], lam, ann)
        s0 = -ceq_np(r0[:, idx], lam, ann)
        delta = (s1 - s0).mean(axis=0)  # draws: mean over seeds of loss(rho)-loss(1/N)
        d = float((loss1 - loss0).mean())
        se = float(np.std(delta, ddof=1))
        sb = -ceq_np(base[:, idx], lam, ann)
        d_rho0 = float((loss1 - (-ceq_np(base, lam, ann))).mean())
        se_rho0 = float(np.std((s1 - sb).mean(axis=0), ddof=1))
        l1 = []
        for x in rs:
            mask = x[5]
            tgt = mask / mask.sum(axis=-1, keepdims=True)
            l1.append(float(np.abs(x[4] - tgt).sum(axis=-1).mean()))
        out[str(rho)] = dict(
            lr=row["lr"],
            wd=row["weight_decay"],
            epochs=int(row["epochs"]),
            val_loss=float(loss1.mean()),
            stored=stored,
            repro_abs_diff=float(diff_stored),
            loss_1overN=float(loss0.mean()),
            delta_vs_1N=d,
            se=se,
            ratio=d / se,
            n_weeks=n,
            delta_vs_rho0=d_rho0,
            se_vs_rho0=se_rho0,
            l1_mean=float(np.mean(l1)),
            l1_per_seed=l1,
        )
        sys.stdout.write(f"{rho}: {json.dumps(out[str(rho)])}\n")
    Path(sys.argv[2]).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
