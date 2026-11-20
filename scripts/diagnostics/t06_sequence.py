"""Read-only source diagnosis of the existing T06 synthetic sequence experiment.

Run from the repository root: uv run python scripts/diagnostics/t06_sequence.py
All generated evidence remains in this directory; no source or protocol file is edited.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from aatc.config import load_protocol, protocol_sha256
from aatc.features.normalizer import Normalizer
from aatc.features.sequences import build_inputs
from aatc.models.residual import ResidualPolicy, SequenceResidual
from aatc.models.static import fit_static
from aatc.portfolio.simulator import combine, simulate
from aatc.training.loss import allocation_loss, mean_variance
from aatc.training.trainer import make_optimizer, predict, seed_everything, train_model

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_suffix(".json")
CONTROL = ROOT / "tests/integration/test_controls.py"
SPLIT = 160
DATA_SEED = 19
MODEL_SEED = 0
LAMBDA = 0.5


def source_hashes() -> dict[str, str]:
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "src").rglob("*.py"))
    }


def save(report: dict[str, Any]) -> None:
    OUTPUT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


def load_controls() -> Any:
    spec = importlib.util.spec_from_file_location("t06_existing_control", CONTROL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def information_audit(x: torch.Tensor, clip: float) -> dict[str, Any]:
    """Fit the audit normalizer only on training rows, never on the held-out control split."""
    n, length, features = x.shape
    dates = pd.bdate_range("1960-01-04", periods=n * length)
    frame = pd.DataFrame(x.numpy().reshape(-1, features), index=dates)
    decisions = dates[length - 1 :: length]
    raw = build_inputs(frame, decisions, length)
    np.testing.assert_array_equal(raw.sequences, x.numpy())
    np.testing.assert_array_equal(raw.last_day, frame.loc[decisions].to_numpy())
    normalizer = Normalizer.fit(frame, dates[SPLIT * length - 1], clip)
    normalized = build_inputs(normalizer.transform(frame), decisions, length)
    raw_signal = x[:, -11, 0].numpy()
    normalized_signal = normalized.sequences[:, -11, 0]
    return {
        "actual_control_normalization": "none: raw generator tensors go directly to train_model",
        "normalization_probe_only": True,
        "shape": list(x.shape),
        "lag_ten_zero_based_row": length - 11,
        "decision_zero_based_row": length - 1,
        "lag_distance_in_trading_rows": 10,
        "raw_signal_unique": np.unique(raw_signal).tolist(),
        "normalized_clipped_signal_unique": np.unique(normalized_signal).tolist(),
        "signal_sign_preserved": bool((np.sign(raw_signal) == np.sign(normalized_signal)).all()),
        "raw_last_day_max_abs": float(x[:, -1].abs().max()),
        "normalized_last_day_max_cross_sample_range": float(
            np.ptp(normalized.last_day, axis=0).max()
        ),
        "last_row_is_decision_day": bool(
            np.array_equal(raw.last_day, frame.loc[decisions].to_numpy())
        ),
        "normalizer_training_rows": SPLIT * length,
        "normalizer_mean_feature_zero": float(normalizer.mean.iloc[0]),
        "normalizer_std_feature_zero": float(normalizer.std.iloc[0]),
    }


def sharpe(net: torch.Tensor, annualization: int) -> float:
    return float(net.mean() / net.std(correction=1)) * math.sqrt(annualization)


def path_metrics(
    model: ResidualPolicy,
    x: torch.Tensor,
    Q: torch.Tensor,
    R: torch.Tensor,
    b: torch.Tensor,
    config: Any,
) -> dict[str, Any]:
    """Evaluate both supplied chronological splits with no fitting or dropout."""
    output = {}
    for name, part in (("train", slice(None, SPLIT)), ("oos", slice(SPLIT, None))):
        alloc = predict(model, x[part])
        result = simulate(combine(alloc, Q[part]), R[part], config.costs.kappa_bps_primary / 10000)
        benchmark = simulate(
            combine(b.softmax(-1).expand(len(alloc), -1), Q[part]),
            R[part],
            config.costs.kappa_bps_primary / 10000,
        )
        with torch.no_grad():
            logits = model(x[part])
        output[name] = {
            "loss": float(mean_variance(result, LAMBDA, config.training.gamma)),
            "static_loss": float(mean_variance(benchmark, LAMBDA, config.training.gamma)),
            "training_smooth_loss": float(allocation_loss(alloc, Q[part], R[part], config, LAMBDA)),
            "delta_sharpe": sharpe(result.net_returns, config.evaluation.annualization)
            - sharpe(benchmark.net_returns, config.evaluation.annualization),
            "allocation_mean": alloc.mean(0).tolist(),
            "allocation_std": alloc.std(0, correction=1).tolist(),
            "max_abs_allocation_deviation_from_static": float((alloc - b.softmax(-1)).abs().max()),
            "residual_logit_std": logits.std(0, correction=1).tolist(),
        }
    return output


def gradient_groups(model: ResidualPolicy) -> dict[str, Any]:
    groups: dict[str, float] = {}
    parameters = {}
    for name, parameter in model.named_parameters():
        norm = 0.0 if parameter.grad is None else float(parameter.grad.norm())
        parameters[name] = norm
        if "projection" in name:
            group = "input_projection"
        elif "position" in name:
            group = "positional_embedding"
        elif "self_attn" in name:
            group = "attention"
        elif ".linear" in name:
            group = "feedforward"
        elif ".norm" in name:
            group = "layer_norms"
        elif "head.0" in name:
            group = "hidden_head"
        else:
            group = "zero_initialized_output_head"
        groups[group] = groups.get(group, 0.0) + norm * norm
    return {
        "groups": {name: math.sqrt(value) for name, value in groups.items()},
        "parameters": parameters,
    }


def batch_audit(model: ResidualPolicy, x: torch.Tensor) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        full = model(x)
        indices = (0, SPLIT, len(x) - 1)
        errors = [
            float((model(x[index : index + 1])[0] - full[index]).abs().max()) for index in indices
        ]
    return {
        "eval_mode": not model.training,
        "indices": list(indices),
        "logit_max_abs_errors": errors,
        "within_1e_12": all(error <= 1e-12 for error in errors),
    }


def attention_audit(model: ResidualPolicy, x: torch.Tensor) -> dict[str, Any]:
    model.eval()
    assert isinstance(model.g, SequenceResidual)
    g = model.g
    layer = g.encoder.layers[0]
    with torch.no_grad():
        hidden = g.projection(x) + g.position(torch.arange(x.shape[1])).unsqueeze(0)
        normalized = layer.norm1(hidden)
        _, weights = layer.self_attn(
            normalized, normalized, normalized, need_weights=True, average_attn_weights=False
        )
        last_token = weights[:, :, -1, :]
        by_head = last_token.mean(0)
        mean = by_head.mean(0)
    return {
        "zero_based_positions": list(range(x.shape[1])),
        "mean_by_position": mean.tolist(),
        "mean_by_head_and_position": by_head.tolist(),
        "lag_ten_weight": float(mean[-11]),
        "largest_mean_position": int(mean.argmax()),
        "sum": float(mean.sum()),
    }


def main() -> None:
    config = load_protocol()
    report: dict[str, Any] = {
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "protocol_sha256": protocol_sha256(),
        "control_sha256": hashlib.sha256(CONTROL.read_bytes()).hexdigest(),
        "source_hashes_before": source_hashes(),
        "torch_version": torch.__version__,
        "data_seed": DATA_SEED,
        "model_seed": MODEL_SEED,
        "registered_epoch_grid": list(config.training.epoch_grid),
        "diagnostic_selection": "none",
    }
    controls = load_controls()
    x, Q, R = controls.control_data(DATA_SEED, signal="sequence")
    report["information"] = information_audit(x, config.features.zscore_clip)
    b = fit_static(Q[:SPLIT], R[:SPLIT], config, LAMBDA)
    report["static_logits"] = b.tolist()
    report["static_allocation"] = b.softmax(-1).tolist()
    report["train_sleeve_mean_returns"] = (Q[:SPLIT] * R[:SPLIT, None, :]).sum(-1).mean(0).tolist()
    save(report)
    print("Information audit and static benchmark saved", flush=True)

    direct_lag = x[:, -11, :].clone()
    oracle = train_model(
        "linear",
        b,
        direct_lag[:SPLIT],
        Q[:SPLIT],
        R[:SPLIT],
        config,
        lambda_=LAMBDA,
        epochs=max(config.training.epoch_grid),
        seed=MODEL_SEED,
    )
    report["oracle"] = path_metrics(oracle, direct_lag, Q, R, b, config)
    save(report)
    print("Direct-lag linear oracle saved", flush=True)

    seed_everything(MODEL_SEED)
    model = ResidualPolicy("transformer", b, config)
    assert isinstance(model.g, SequenceResidual)
    initial_position = model.g.position.weight.detach().clone()
    with torch.no_grad():
        projected = model.g.projection(x[:SPLIT])
    report["position_initial"] = {
        "all_zero": bool((initial_position == 0).all()),
        "norm": float(initial_position.norm()),
        "std": float(initial_position.std(correction=1)),
        "projected_input_rms": float(projected.square().mean().sqrt()),
        "position_rms": float(initial_position.square().mean().sqrt()),
    }
    report["batch_initial"] = batch_audit(model, x)
    optimizer = make_optimizer(model, config)
    report["gradients"] = {}
    report["checkpoints"] = {}
    for step in range(max(config.training.epoch_grid)):
        model.train()
        optimizer.zero_grad()
        loss = allocation_loss(model(x[:SPLIT]).softmax(-1), Q[:SPLIT], R[:SPLIT], config, LAMBDA)
        loss.backward()
        if step in (0, 1, 10, 100):
            report["gradients"][str(step)] = gradient_groups(model)
            report["gradients"][str(step)]["training_dropout_loss"] = float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.g.parameters(), config.training.grad_clip_norm)
        optimizer.step()
        epoch = step + 1
        if epoch in config.training.epoch_grid:
            report["checkpoints"][str(epoch)] = path_metrics(model, x, Q, R, b, config)
            report["checkpoints"][str(epoch)]["position_norm"] = float(
                model.g.position.weight.detach().norm()
            )
            save(report)
            print(f"Transformer checkpoint {epoch} saved", flush=True)
    final_position = model.g.position.weight.detach()
    report["position_final"] = {
        "norm": float(final_position.norm()),
        "std": float(final_position.std(correction=1)),
        "change_norm": float((final_position - initial_position).norm()),
    }
    report["batch_final"] = batch_audit(model, x)
    report["attention_train"] = attention_audit(model, x[:SPLIT])
    report["attention_oos"] = attention_audit(model, x[SPLIT:])
    report["source_hashes_after"] = source_hashes()
    report["source_unchanged"] = report["source_hashes_before"] == report["source_hashes_after"]
    assert report["source_unchanged"]
    save(report)
    print("Diagnosis evidence complete; src unchanged", flush=True)


if __name__ == "__main__":
    main()
