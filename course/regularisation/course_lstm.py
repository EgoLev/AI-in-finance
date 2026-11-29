"""Synthetic mechanism probes for the excluded LSTM."""

from __future__ import annotations

import json
import math
import runpy
from pathlib import Path

import torch
from course_regularisation import write_json

from aatc.config import load_protocol
from aatc.models.residual import ResidualPolicy
from aatc.models.static import fit_static
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import allocation_loss
from aatc.training.trainer import make_optimizer, predict, seed_everything


def lstm_diagnostics(root: Path, threads: int = 2) -> None:
    config = load_protocol()
    lambda_ = config.training.lambda_
    assert lambda_ is not None
    fixture = runpy.run_path("tests/integration/test_controls.py")["control_data"]
    output = root / "lstm_diagnostics.json"
    diagnostics = json.loads(output.read_text()) if output.exists() else []
    root.mkdir(parents=True, exist_ok=True)
    cases = (("tiny_last", 7, 30, 30), ("lag_10", 19, 256, 160), ("lag_1", 19, 256, 160))
    for case, seed, count, ntrain in cases:
        settings = ((0.001, False), (0.01, False), (0.001, True))
        if case == "lag_1":
            settings = settings[-1:]
        completed = {(item["case"], item["lr"], item["centered_anchor"]) for item in diagnostics}
        pending = [(lr, center) for lr, center in settings if (case, lr, center) not in completed]
        if not pending:
            continue
        x, q, r = fixture(seed, periods=count, signal="last" if count == 30 else "sequence")
        if case == "lag_1":
            x[:, [-11, -2], 0] = x[:, [-2, -11], 0]
        tx, tq, tr = x[:ntrain], q[:ntrain], r[:ntrain]
        anchor = fit_static(tq, tr, config, lambda_)
        for lr, center in pending:
            seed_everything(0)
            torch.set_num_threads(threads)
            model = ResidualPolicy("lstm", torch.zeros_like(anchor) if center else anchor, config)
            model.eval()
            with torch.no_grad():
                seq, (hidden, _) = model.g.recurrence(tx)
                torch.testing.assert_close(seq[:, -1], hidden[-1], rtol=0, atol=0)
            px = tx.detach().clone().requires_grad_()
            signal = model.g.recurrence(px)[1][0][-1, :, 0].sum()
            gradient = torch.autograd.grad(signal, px)[0].abs().mean(dim=(0, 2))
            optimizer = make_optimizer(model, config, lr=lr, weight_decay=0.01)
            checkpoints = []
            for epoch in range(301):
                if epoch in (0, 1, 30, 100, 300):
                    alloc = predict(model, tx)
                    record = {
                        "epoch": epoch,
                        "train_loss": float(
                            allocation_loss(alloc, tq, tr, config, lambda_, training=False)
                        ),
                        "allocation_std": alloc.std(dim=0).tolist(),
                        "vertex_share": float(((alloc == 1).any(dim=1)).double().mean()),
                    }
                    if ntrain < count:
                        test = predict(model, x[ntrain:])
                        baseline = anchor.softmax(dim=0).expand_as(test)
                        outcomes = [
                            simulate(combine(a, q[ntrain:]), r[ntrain:], 0.0005).net_returns
                            for a in (test, baseline)
                        ]
                        one, two = (float(v.mean() / v.std()) * math.sqrt(52) for v in outcomes)
                        record["held_out_delta_sharpe_vs_archived_static"] = one - two
                    checkpoints.append(record)
                if epoch == 300:
                    break
                model.train()
                optimizer.zero_grad()
                loss = allocation_loss(model(tx), tq, tr, config, lambda_)
                loss.backward()
                if epoch < 2:
                    checkpoints[-1][f"step_{epoch + 1}_recurrent_gradient_norm"] = float(
                        model.g.recurrence.weight_ih_l0.grad.norm()
                    )
                    checkpoints[-1][f"step_{epoch + 1}_head_gradient_norm"] = float(
                        model.g.head[-1].weight.grad.norm()
                    )
                torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
                optimizer.step()
            diagnostics.append(
                {
                    "case": case,
                    "lr": lr,
                    "centered_anchor": center,
                    "archived_anchor": anchor.softmax(-1).tolist(),
                    "lag_10_to_last_hidden_gradient_ratio": float(gradient[-11] / gradient[-1]),
                    "checkpoints": checkpoints,
                }
            )
            write_json(output, diagnostics)
            print(f"LSTM synthetic probe: {case}, lr={lr}, centered anchor={center}", flush=True)
    print(f"{len(diagnostics)} completed synthetic probes in {output}.")
