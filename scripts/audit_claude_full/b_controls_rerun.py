"""Study-2 synthetic-control re-run + attribution (audit). In-memory only: nothing is written to
results/. Uses only synthetic control data (no market data).

  python scripts/audit_claude_full/b_controls_rerun.py reproduce   # recorded vs re-run values
  python scripts/audit_claude_full/b_controls_rerun.py attribute   # anchor / budget attribution
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from aatc.config import load_protocol
from aatc.study2.accounting import engine
from aatc.study2.policy import Policy, fresh_static
from aatc.study2.workflow import control_data, normalized_control, policy_control
from aatc.training.trainer import seed_everything

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_protocol(ROOT / "configs/protocol.yaml")
KAPPA = 5e-4


def evaluate(model, batch, split, signal):
    loss, sim = engine(4, batch[1].shape[1])
    x, q, r = batch if signal == "overfit" else tuple(t[split:] for t in batch)
    with torch.no_grad():
        a = model(x)
        anchor = torch.full_like(a, 1 / q.shape[1])
        learned = sim((a.unsqueeze(-1) * q).sum(1), r, KAPPA).net_returns
        base = sim((anchor.unsqueeze(-1) * q).sum(1), r, KAPPA).net_returns
        d = float(
            learned.mean() / learned.std(correction=1) - base.mean() / base.std(correction=1)
        ) * math.sqrt(52)
        gain = float(
            loss(anchor, q, r, CONFIG, 0.5, training=False)
            - loss(a, q, r, CONFIG, 0.5, training=False)
        )
    return d, gain, a


def fit_with_anchor(name, train, anchor, epochs, lr, wd):
    x, q, r = train
    seed_everything(0)
    model = Policy(name, x.shape[-1], q.shape[1], CONFIG)
    if anchor is not None:
        model.anchor.copy_(anchor)
    opt = torch.optim.AdamW(model.g.parameters(), lr=lr, weight_decay=wd)
    loss, _ = engine(r.shape[1], q.shape[1])
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        obj = loss(model(x), q, r, CONFIG, 0.5)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), CONFIG.training.grad_clip_norm)
        opt.step()
    return model.eval()


def run(name, signal, seed, lr, wd, epochs, anchor="uniform"):
    periods = 30 if signal == "overfit" else 256
    split = 30 if signal == "overfit" else 160
    batch = control_data("A1a", seed, signal, periods=periods)
    batch, _ = normalized_control(batch, split, CONFIG.features.zscore_clip)
    train = tuple(t[:split] for t in batch)
    a = None
    if anchor == "static":
        b = fresh_static(train[1], train[2], CONFIG, 0.5)
        a = b.softmax(-1)
    model = fit_with_anchor(name, train, a, epochs, lr, wd)
    d, gain, alloc = evaluate(model, batch, split, signal)
    return (
        d,
        gain,
        (a.tolist() if a is not None else None),
        float((alloc.max(-1).values > 0.999).double().mean()),
    )


def reproduce():
    out = {}
    for tag in ("controls-A1a-D066", "controls-A1a-selected"):
        ev = json.loads((ROOT / f"docs/study2/evidence/{tag}.json").read_text())
        rows = []
        pick = [u for u in ev["units"] if u["unit"]["control"] == "noise"] + [
            u
            for u in ev["units"]
            if u["unit"]["id"]
            in ("sequence-transformer", "sequence-mlp", "last-linear", "last-mlp", "overfit-linear")
        ]
        for rec in pick:
            unit = dict(rec["unit"])
            t = time.time()
            _, m = policy_control(ROOT, unit)
            rows.append(
                {
                    "id": unit["id"],
                    "recorded": rec["metrics"]["delta_sharpe"],
                    "rerun": m["delta_sharpe"],
                    "absdiff": abs(rec["metrics"]["delta_sharpe"] - m["delta_sharpe"]),
                    "gain_recorded": rec["metrics"]["loss_improvement"],
                    "gain_rerun": m["loss_improvement"],
                    "sec": round(time.time() - t, 1),
                }
            )
            print(rows[-1], flush=True)
        out[tag] = rows
    (ROOT / "scripts/audit_claude_full/out_b_controls_reproduce.json").write_text(
        json.dumps(out, indent=1)
    )


def attribute():
    out = {}
    # Linear noise: 20 datasets, various anchors / budgets
    configs = {
        "S2_uniform_lr1e-3_wd1e-2_ep1000": ("uniform", 1e-3, 1e-2, 1000),
        "uniform_lr1e-2_wd1e-2_ep100 (Study1 Linear selected)": ("uniform", 1e-2, 1e-2, 100),
        "static_anchor_lr1e-3_wd1e-2_ep1000": ("static", 1e-3, 1e-2, 1000),
        "static_anchor_lr1e-2_wd1e-2_ep100 (Study1 recipe)": ("static", 1e-2, 1e-2, 100),
        "uniform_lr1e-3_wd1e-2_ep100": ("uniform", 1e-3, 1e-2, 100),
    }
    for tag, (anc, lr, wd, ep) in configs.items():
        vals, share = [], []
        for seed in range(20):
            d, _, _, vs = run("linear", "noise", seed, lr, wd, ep, anc)
            vals.append(d)
            share.append(vs)
        v = np.array(vals)
        out[f"noise-linear::{tag}"] = dict(
            mean=float(v.mean()),
            se=float(v.std(ddof=1) / math.sqrt(20)),
            vertex_share=float(np.mean(share)),
        )
        print("noise-linear", tag, out[f"noise-linear::{tag}"], flush=True)
    # last-day signal, linear
    for tag, (anc, lr, wd, ep) in configs.items():
        d, g, a, vs = run("linear", "last", 19, lr, wd, ep, anc)
        out[f"last-linear::{tag}"] = dict(delta_sharpe=d, gain=g, anchor=a, vertex_share=vs)
        print("last-linear", tag, out[f"last-linear::{tag}"], flush=True)
    # sequence transformer under varied budgets/anchor
    seq = {
        "uniform_lr1e-3_wd1e-2_ep1000 (corrected control)": ("uniform", 1e-3, 1e-2, 1000),
        "uniform_lr1e-2_wd1e-4_ep100 (selected)": ("uniform", 1e-2, 1e-4, 100),
        "uniform_lr1e-3_wd1e-4_ep100": ("uniform", 1e-3, 1e-4, 100),
        "uniform_lr1e-2_wd1e-4_ep1000": ("uniform", 1e-2, 1e-4, 1000),
        "static_lr1e-3_wd1e-4_ep1000 (Study1 selected)": ("static", 1e-3, 1e-4, 1000),
    }
    for tag, (anc, lr, wd, ep) in seq.items():
        t = time.time()
        d, g, a, vs = run("transformer", "sequence", 19, lr, wd, ep, anc)
        out[f"sequence-transformer::{tag}"] = dict(
            delta_sharpe=d, gain=g, anchor=a, vertex_share=vs, sec=round(time.time() - t, 1)
        )
        print("sequence-transformer", tag, out[f"sequence-transformer::{tag}"], flush=True)
    d, g, a, vs = run("mlp", "sequence", 19, 1e-3, 1e-2, 1000, "static")
    out["sequence-mlp::static_lr1e-3_wd1e-2_ep1000"] = dict(delta_sharpe=d)
    # oracle bound for last/sequence: allocate 100% to asset 0 if obs=+1 else asset 1
    b = control_data("A1a", 19, "last", 256)
    obs = b[0][:, -1, 0].numpy()
    r = b[2].numpy()
    pick = np.where(obs > 0, r[:, 0], r[:, 1])
    base = r[:, :3].mean(1)
    out["oracle_last_annual_sharpe_no_cost"] = float(
        pick[160:].mean() / pick[160:].std(ddof=1) * math.sqrt(52)
    )
    out["uniform_anchor_annual_sharpe_no_cost"] = float(
        base[160:].mean() / base[160:].std(ddof=1) * math.sqrt(52)
    )
    (ROOT / "scripts/audit_claude_full/out_b_controls_attribute.json").write_text(
        json.dumps(out, indent=1)
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    {"reproduce": reproduce, "attribute": attribute}[sys.argv[1]]()
