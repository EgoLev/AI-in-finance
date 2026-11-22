"""Optional D-066 standalone forecast accuracy; no policy imports, targets or allocations."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc.data.returns import close_to_close
from aatc.study2.forecaster import Pool, ewma, fit_volatility, qlike
from aatc.study2.inputs import draft, load_pool, load_primary
from aatc.study2.risk import HarSpec, fit_har, forecast_har

Array = npt.NDArray[np.float64]


def cost_bound(root: Path) -> dict[str, Any]:
    """Project from the saved measured dev fit including I/O/scoring, using date spans only."""
    spec = draft(root)
    path = root / "docs/study2/evidence/forecaster-calibration.json"
    measured = json.loads(path.read_text("utf-8"))["units"][0]["seconds"]
    first, last = spec["forecast_evaluation"]["years"]
    # 1926..2025 versus 1926..2010, plus 25% margin and ten minutes scoring/process overhead.
    ratio = (last - 1926) / (2010 - 1926)
    hours = ((last - first + 1) * measured * ratio * 1.25 + 600) / 3600
    return dict(
        measured_dev_unit_seconds=measured,
        span_ratio=ratio,
        projected_hours=hours,
        eligible=hours <= spec["forecast_evaluation"]["cost_limit_hours"],
        method="measured full dev unit per annual fit, span scaling, 25% margin, 600s overhead",
    )


def dm_test(difference: Array, lag: int) -> dict[str, float]:
    """Two-sided normal DM on chronological settled daily losses, Bartlett HAC fixed lag."""
    if difference.ndim != 1 or len(difference) <= lag or not np.isfinite(difference).all():
        raise ValueError("complete finite chronological loss differences required")
    mean = float(difference.mean())
    centered = difference - mean
    variance = float(centered @ centered / len(centered))
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * float(centered[k:] @ centered[:-k] / len(centered))
    se = math.sqrt(max(variance, 0) / len(centered))
    p = math.erfc(abs(mean) / (math.sqrt(2) * se)) if se else (1.0 if mean == 0 else 0.0)
    return dict(mean_loss_difference=mean, HAC_SE=se, p=p)


def holm(p: list[float]) -> list[float]:
    """Fixed full family, monotone step-down adjusted p-values in original order."""
    if not p or not np.isfinite(p).all() or min(p) < 0 or max(p) > 1:
        raise ValueError("nonempty valid p-values required")
    order = np.argsort(p, kind="stable")
    result = np.empty(len(p))
    result[order] = np.minimum(
        1, np.maximum.accumulate([(len(p) - i) * p[j] for i, j in enumerate(order)])
    )
    return result.tolist()


def fit_year(root: Path, unit: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Annual cold fit through previous year; score primary ETF targets settled by snapshot end."""
    from aatc.study2.workflow import forecast_spec

    spec = draft(root)
    if not cost_bound(root)["eligible"]:
        raise RuntimeError("optional forecast evaluation registered, not executed: cost >2h")
    settings = spec["forecast_evaluation"]
    year = unit["year"]
    train_end = pd.Timestamp(year=year - 1, month=12, day=31)
    cutoff = min(pd.Timestamp(spec["data"]["cutoff"]), pd.Timestamp(year=year + 1, month=1, day=10))
    fspec = forecast_spec(spec)
    training = Pool(load_pool(root, train_end), train_end, fspec)
    model, _ = fit_volatility(training, epochs=settings["LSTM_epochs"], device=unit["device"])
    frames = load_primary(root, cutoff)
    series = {asset: close_to_close(frames[asset], log=True) for asset in settings["assets"]}
    scoring = Pool(
        {a: series[a] for a in settings["assets"]},
        cutoff,
        replace(fspec, stride=1),
        normalizer=(training.mean, training.std),
    )
    positions = [
        i for i, (group, t, _) in enumerate(scoring.offsets) if scoring.dates[group][t].year == year
    ]
    predicted: dict[int, float] = {}
    for start in range(0, len(positions), fspec.batch_size):
        ids = positions[start : start + fspec.batch_size]
        x = torch.stack([scoring[i][0] for i in ids]).to(unit["device"])
        with torch.no_grad():
            values = model(x).exp().cpu().numpy().astype(np.float64)
        predicted.update(zip(ids, values, strict=True))
    arrays = {"state::" + k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    arrays.update(
        normalizer_mean=training.mean,
        normalizer_std=training.std,
        forecast_year=np.array(year, dtype=np.int64),
    )
    hspec = HarSpec(tuple(spec["risk"]["har_windows"]), fspec.horizon, spec["risk"]["min_fit_rows"])
    for asset in settings["assets"]:
        source = series[asset].dropna()
        hf = fit_har(source, train_end, hspec)
        arrays[asset + "::HAR_coefficients"] = hf.coefficients
        ev = pd.Series(
            ewma(np.asarray(source, dtype=np.float64), spec["risk"]["ewma_lambda"]),
            index=source.index,
        )
        ids = [i for i in positions if scoring.names[scoring.offsets[i][0]] == asset]
        dates = pd.DatetimeIndex(
            [scoring.dates[scoring.offsets[i][0]][scoring.offsets[i][1]] for i in ids]
        )
        realized = np.exp([scoring.offsets[i][2] for i in ids])
        forecasts = {
            "LSTM": np.array([predicted[i] for i in ids]),
            "EWMA": fspec.horizon * ev.reindex(dates).to_numpy(),
            "HAR-RV": np.array([forecast_har(hf, source, day, hspec) ** 2 for day in dates]),
        }
        arrays[asset + "::dates"] = dates.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        arrays[asset + "::realized"] = realized
        for method, values in forecasts.items():
            arrays[asset + "::" + method] = values
    return arrays, dict(
        year=year,
        training_windows=len(training),
        epochs=settings["LSTM_epochs"],
        device=unit["device"],
        dtype="float32",
        policy_input=False,
        torch_version=torch.__version__,
        CUDA_version=torch.version.cuda,
        GPU_name=torch.cuda.get_device_name(0) if unit["device"] == "cuda" else None,
        GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated()
        if unit["device"] == "cuda"
        else 0,
    )


def summarize(arrays: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    """Report every ETF/method/loss and all twelve fixed DM contrasts; no result selects policy."""
    settings = spec["forecast_evaluation"]
    scores, tests, annual = [], [], []
    for asset in settings["assets"]:
        realized = np.concatenate([a[asset + "::realized"] for a in arrays])
        losses = {}
        for method in ("LSTM", "EWMA", "HAR-RV"):
            values = np.concatenate([a[asset + "::" + method] for a in arrays])
            floor = spec["risk"]["variance_floor"]
            losses[method] = {
                "QLIKE": qlike(realized, values, floor),
                "MSE-log-variance": (
                    np.log(np.maximum(realized, floor)) - np.log(np.maximum(values, floor))
                )
                ** 2,
            }
            scores.append(
                dict(
                    asset=asset,
                    method=method,
                    **{k: float(v.mean()) for k, v in losses[method].items()},
                )
            )
            for unit in arrays:
                if "forecast_year" in unit:
                    y, f = unit[asset + "::realized"], unit[asset + "::" + method]
                    annual.append(
                        dict(
                            year=int(unit["forecast_year"]),
                            asset=asset,
                            method=method,
                            QLIKE=float(qlike(y, f, floor).mean()),
                            log_MSE=float(
                                (
                                    (np.log(np.maximum(y, floor)) - np.log(np.maximum(f, floor)))
                                    ** 2
                                ).mean()
                            ),
                        )
                    )
        for method in ("LSTM", "EWMA"):
            for loss in settings["metrics"]:
                test = dm_test(
                    losses[method][loss] - losses["HAR-RV"][loss], settings["DM_HAC_lag"]
                )
                tests.append(dict(asset=asset, method=method, loss=loss, **test))
    if len(tests) != settings["Holm_family_size"]:
        raise ValueError("complete registered forecast family required")
    for test, adjusted in zip(tests, holm([t["p"] for t in tests]), strict=True):
        test["Holm_p"] = adjusted
    return dict(
        passed=True,
        scores=scores,
        annual_scores=annual,
        tests=tests,
        policy_input=False,
        interpretation="secondary forecast accuracy only; original HAR fallback unchanged",
    )
