"""Study 2 registered evaluation from saved outputs only (D-066/D-067/D-068/D-072/D-073).

No model fitting, no network, no GPU, no sealed market data. Every statistic reuses a frozen
definition: inherited paired stationary bootstrap, placebo null, Holm, metrics, the shared
simulator (private dimension bindings) and the Study 1 descriptive post-hoc functions. Study 1
outputs are read only here, in the final isolated comparison, after hash verification; no Study 1
fitted weights or normalizers are loaded (only saved per-seed allocations, sleeves and returns).

Run from any directory:  uv run --frozen python scripts/study2_eval/evaluate.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from aatc.config import IRX_DAYS_PER_YEAR, Protocol, load_protocol
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.evaluation.inference import bootstrap_pair, placebo_null
from aatc.evaluation.metrics import paired_estimands, path_metrics
from aatc.evaluation.posthoc import (
    case_moves,
    decomposition,
    fold_means,
    hac_attribution,
    intensity,
    placebo_intensities,
    replay,
)
from aatc.models.allocation import simplex_vertex_mask
from aatc.models.static import passive_weights
from aatc.study2.accounting import bind, engine
from aatc.study2.artifacts import read_arrays
from aatc.study2.forecast_evaluation import dm_test, holm, summarize
from aatc.study2.forecaster import qlike
from aatc.study2.inputs import BASE_ASSETS, draft, load_primary
from aatc.study2.production import suspicious_metrics
from aatc.study2.walk import replay_stitched
from aatc.training.trainer import seed_ensemble
from aatc.walkforward import read_npz

Array = npt.NDArray[np.float64]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/study2/evaluation"
A1A = ROOT / "results/study2/releases/A1a-D067"
A1A_RAW = ROOT / "results/study2/runs/A1a"
K_RUN = ROOT / "results/study2/runs/K"
FORECAST = ROOT / "results/study2/runs/forecaster-evaluation"
ELIGIBILITY = ROOT / "results/study2/eligibility/D072"
S1_FINAL = ROOT / "results/final"

A1A_LABEL = "hard stop 4 triggered; pre-registered leak checks passed; released under D-067"
K_LABEL = (
    "sleeve C = EWC under D-072 (EWJ and EWU failed the split check; EWC passed; "
    "selection by data eligibility only)"
)
DESIGN_DISCLOSURE = (
    "A1 was designed after seeing Study 1's 2013-2026 test results. Its evidence on 2013-2026 "
    "is weaker; sealed K confirmation is the decisive test. K is cross-market transfer in "
    "historical regimes, not independent future-time evidence. Changing only sleeve C is a "
    "narrower test than replacing the whole equity universe. (PROTOCOL section 1, verbatim "
    "apart from punctuation)"
)
# Verbatim withdrawal reasons; main() verifies each occurs in the frozen documents.
WITHDRAWN_REASONS = {
    "docs/study2/PROTOCOL.md (D-066 normative revision)": (
        "A1b and dependent A1c are withdrawn: registered, not executed. Their design and all "
        "failed evidence remain historical, with no further fits."
    ),
    "docs/study2/DECISIONS.md (D-066 [human])": (
        "Before freeze, using synthetic evidence only: withdraw A1b and dependent A1c, "
        "retaining both as registered, not executed."
    ),
    "docs/study2/DECISIONS.md (D-064 BLOCKED, cause)": ("required Linear risk control fails."),
}
FORECAST_AUDIT_TEXT = (
    "The historical synthetic -7.5066 QLIKE gap was diagnosed (docs/study2/audit-claude.md; "
    "accepted in D-066) as an optimizer budget mismatch (about 10 versus about 975 optimizer "
    "steps, unstandardized target), not LSTM forecasting skill."
)
OUTPUT_FILES = ("primary.json", "secondary.json", "K.json", "forecaster.json", "diagnostics.json")
# Holm-26 slots in PROTOCOL section 6 order; only slot 2 is executed (D-066/D-068).
HOLM26_CONTRASTS = (
    "A1b Transformer - A",
    "A1a Transformer - A (matched Study 1 seeds 0-4 Transformer ensemble)",
    "A1b - A1a Transformer",
    "A1b EW sleeves -> fresh static",
    "A1b fresh static -> Linear",
    "A1b Linear -> MLP",
    "A1b MLP -> Transformer",
    "A1b Linear-flat - Linear",
    "A1b Transformer - SPY",
    "A1b Transformer - 60:40 SPY:IEF",
    "A1b Transformer - equal-four-assets",
    "A1c - A1b Transformer",
    "A1c Transformer - its own equal-sleeve anchor",
)
LIVE_SLOT = 2


# --------------------------------------------------------------------------- pure helpers


def centred_p(boot: Array, hat: Array) -> Array:
    """PROTOCOL section 6 centred two-sided p=(1+#{|d*-d^|>=|d^|})/(draws+1), per endpoint."""
    boot, hat = np.asarray(boot, dtype=np.float64), np.asarray(hat, dtype=np.float64)
    if boot.ndim != 2 or hat.shape != boot.shape[1:]:
        raise ValueError("bootstrap draws [draws, endpoints] and point estimates must align")
    count = (np.abs(boot - hat) >= np.abs(hat)).sum(axis=0)
    return np.asarray((1 + count) / (boot.shape[0] + 1), dtype=np.float64)


def holm_padded(live: list[float], family: int) -> list[float]:
    """Holm over the fixed family; non-executed endpoints keep p=1 (never repurposed)."""
    if not live or len(live) > family:
        raise ValueError("live endpoints must be a nonempty part of the family")
    return holm([*live, *([1.0] * (family - len(live)))])[: len(live)]


def study1_ensemble(folds: list[dict[str, Array]], model: str, seeds: Iterable[int]) -> Array:
    """Study 1 ensemble rule per fold (frozen seed_ensemble over saved seed allocations)."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one seed required")
    return np.concatenate(
        [
            seed_ensemble([torch.tensor(fold[f"{model}_seed_{s}"]) for s in seeds]).numpy()
            for fold in folds
        ]
    )


def vertex_share(allocations: Array) -> float:
    """Exact simplex-vertex share (src/aatc/evaluation/primary.py definition), no tolerance."""
    return float(simplex_vertex_mask(torch.tensor(allocations)).double().mean())


def max_abs(a: Any, b: Any) -> float:
    """Maximum absolute difference of two equally shaped numeric arrays."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def clean(value: Any) -> Any:
    """JSON-safe full-precision conversion; non-finite floats become null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


# --------------------------------------------------------------------------- provenance


class Ledger:
    """Record the sha256 of every input file actually used; optionally enforce a pinned hash."""

    def __init__(self) -> None:
        self.hashes: dict[str, str] = {}

    def use(self, path: Path, expected: str | None = None) -> Path:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"hash mismatch for {path}")
        self.hashes[path.relative_to(ROOT).as_posix()] = digest
        return path

    def json(self, path: Path, expected: str | None = None) -> Any:
        return json.loads(self.use(path, expected).read_text("utf-8"))

    def subset(self, prefixes: Iterable[str]) -> dict[str, str]:
        keys = tuple(prefixes)
        return {k: v for k, v in sorted(self.hashes.items()) if k.startswith(keys)}


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout

    porcelain = [line for line in git("status", "--porcelain").splitlines() if line.strip()]
    return dict(head=git("rev-parse", "HEAD").strip(), dirty=bool(porcelain), dirty_paths=porcelain)


# --------------------------------------------------------------------------- accounting


def simulate_policy(
    allocations: Array,
    sleeves: Array,
    returns: Array,
    execution: Any,
    exits: Any,
    config: Protocol,
) -> dict[str, Array]:
    """Shared Study 2 replay (replay_stitched) plus the same simulator's turnover/costs."""
    path = replay_stitched(
        [
            dict(
                allocations=allocations,
                sleeves=sleeves,
                returns=returns,
                execution=execution,
                exit=exits,
            )
        ],
        config,
    )
    _, simulator = engine(returns.shape[1], sleeves.shape[1])
    positions = np.einsum("tk,tki->ti", allocations, sleeves)
    result = simulator(
        torch.tensor(positions), torch.tensor(returns), config.costs.kappa_bps_primary / 10000
    )
    if not np.array_equal(result.net_returns.numpy(), path["net"]):
        raise ValueError("simulator turnover replay disagrees with replay_stitched")
    return dict(
        net=path["net"],
        turnover=result.turnover.numpy(),
        costs=result.costs.numpy(),
        positions=positions,
    )


def simulate_weights(weights: Array, returns: Array, config: Protocol) -> dict[str, Array]:
    """Passive asset targets through the same bound simulator (rebalanced weekly, 5 bp)."""
    _, simulator = engine(returns.shape[1], 3)
    result = simulator(
        torch.tensor(weights), torch.tensor(returns), config.costs.kappa_bps_primary / 10000
    )
    return dict(
        net=result.net_returns.numpy(),
        turnover=result.turnover.numpy(),
        costs=result.costs.numpy(),
        positions=weights,
    )


def scores_of(net: Array, rf: Array, config: Protocol) -> Array:
    assert config.training.lambda_ is not None
    return paired_estimands(net, rf, config.evaluation.annualization, config.training.lambda_)


def contrast(
    model: Array, bench: Array, rf: Array, config: Protocol, *, source: str, label: str
) -> dict[str, Any]:
    """Inherited paired stationary bootstrap at registered block 8 plus sensitivities 4/13."""
    hat = scores_of(model, rf, config) - scores_of(bench, rf, config)
    settings = config.evaluation.bootstrap
    blocks: dict[str, Any] = {}
    for block in (settings.mean_block, *settings.block_sensitivity):
        ci, draws = bootstrap_pair(model, bench, rf, config, block)
        p = centred_p(draws, hat)
        blocks[str(block)] = dict(
            block_role="registered_block" if block == settings.mean_block else "sensitivity_block",
            ci95_sharpe=[ci[0, 0], ci[1, 0]],
            ci95_ceq=[ci[0, 1], ci[1, 1]],
            p_centred_sharpe=p[0],
            p_centred_ceq=p[1],
        )
    return dict(
        label=label,
        delta_sharpe=hat[0],
        delta_ceq=hat[1],
        bootstrap=dict(
            method="paired stationary, percentile 95%",
            draws=settings.draws,
            seed=settings.seed,
            lambda_=config.training.lambda_,
        ),
        blocks=blocks,
        source=source,
    )


def levels(
    path: dict[str, Array],
    rf: Array,
    config: Protocol,
    calendar_days: float,
    asset_names: tuple[str, ...],
    allocations: Array | None,
) -> dict[str, Any]:
    """path_metrics plus mean return, asset exposures and (if any) sleeve weights/vertex share."""
    assert config.training.lambda_ is not None
    stats: dict[str, Any] = path_metrics(
        path["net"],
        rf,
        path["turnover"],
        path["costs"],
        annualization=config.evaluation.annualization,
        lambda_=config.training.lambda_,
        calendar_days=calendar_days,
    )
    stats["mean_weekly_return"] = float(path["net"].mean())
    stats["annualized_mean_return"] = float(path["net"].mean() * config.evaluation.annualization)
    stats.update(
        {f"exposure_{a}": float(path["positions"][:, i].mean()) for i, a in enumerate(asset_names)}
    )
    if allocations is not None:
        stats.update(
            {f"mean_weight_{s}": float(allocations[:, i].mean()) for i, s in enumerate("ABC")}
        )
        stats["vertex_share"] = vertex_share(allocations)
    return stats


# --------------------------------------------------------------------------- variant loading


def risk_free_like_finish_walk(
    spec: dict[str, Any], config: Protocol, data: dict[str, Any]
) -> Array:
    """Mirror production.finish_walk: decision-known IRX compounded over execution->exit days."""
    frames = load_primary(ROOT, pd.Timestamp(spec["data"]["cutoff"]))
    market = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    decisions = data["decision"].astype("datetime64[ns]")
    execution = data["execution"].astype("datetime64[ns]")
    exits = data["exit"].astype("datetime64[ns]")
    rates = align_irx(market, config).reindex(pd.DatetimeIndex(decisions)).to_numpy()
    days = (exits - execution) / np.timedelta64(1, "D")
    return np.asarray((1 + rates / 100) ** (days / IRX_DAYS_PER_YEAR) - 1, dtype=np.float64)


def policies_of(data: dict[str, Any]) -> list[str]:
    return sorted({k.split("::")[0] for k in data if k.endswith("::net")})


def variant_paths(
    data: dict[str, Any], models: list[str], seeds: list[int], config: Protocol
) -> tuple[dict[str, dict[str, Array]], dict[str, Any]]:
    """Replay every saved policy; verify ensembles, shared inputs and saved nets exactly."""
    checks: dict[str, Any] = {}
    sleeves, returns = data["anchor::sleeves"], data["anchor::returns"]
    for name in policies_of(data):
        if not (
            np.array_equal(data[name + "::sleeves"], sleeves)
            and np.array_equal(data[name + "::returns"], returns)
        ):
            raise ValueError("policies must share identical sleeves/returns")
    if not np.array_equal(data["anchor::allocations"], np.full_like(sleeves[:, :, 0], 1 / 3)):
        raise ValueError("anchor must be the uniform 1/3 allocation")
    checks["ensemble_allocation_max_abs_diff_vs_mean_of_seeds"] = {
        m: max_abs(
            data[m + "::allocations"],
            np.mean([data[f"{m}-{s}::allocations"] for s in seeds], axis=0),
        )
        for m in models
    }
    paths = {
        name: simulate_policy(
            data[name + "::allocations"], sleeves, returns, data["execution"], data["exit"], config
        )
        for name in policies_of(data)
    }
    checks["replayed_net_max_abs_diff_vs_saved"] = max(
        max_abs(paths[n]["net"], data[n + "::net"]) for n in paths
    )
    return paths, checks


def fold_split(execution: Any) -> tuple[npt.NDArray[np.int64], list[int]]:
    years = pd.DatetimeIndex(execution).year.to_numpy(dtype=np.int64)
    return years, sorted(int(y) for y in np.unique(years))


def placebo(
    data: dict[str, Any], rf: Array, config: Protocol, scores: dict[str, Array]
) -> tuple[Array, dict[str, float], dict[str, float]]:
    """Exactly finish_walk's bound placebo_null (uniform anchors per fold) and hard-stop-4 ranks."""
    years, fold_years = fold_split(data["execution"])
    returns = data["anchor::returns"]
    loss, simulator = engine(returns.shape[1], 3)
    null = bind(placebo_null, simulate=simulator, combine=loss.__globals__["combine"])(
        [np.full(3, 1 / 3) for _ in fold_years],
        [data["anchor::sleeves"][years == y] for y in fold_years],
        returns,
        rf,
        config,
    )
    suspicious, ranks = suspicious_metrics(scores, null)
    return np.asarray(null), suspicious, ranks


def diagnostics(
    data: dict[str, Any],
    paths: dict[str, dict[str, Array]],
    rf: Array,
    config: Protocol,
    spy_excess: Array,
    asset_names: tuple[str, ...],
    label: str,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Registered diagnostics (PROTOCOL section 6) for every policy and seed; descriptive only."""
    assert config.training.lambda_ is not None
    ann, lam = config.evaluation.annualization, config.training.lambda_
    years, fold_years = fold_split(data["execution"])
    sleeves, returns = data["anchor::sleeves"], data["anchor::returns"]
    anchor_alloc = data["anchor::allocations"]
    anchor_net = paths["anchor"]["net"]
    lengths = [int((years == y).sum()) for y in fold_years]
    null_l1 = placebo_intensities([np.full(3, 1 / 3) for _ in fold_years], lengths, config)
    per_policy: dict[str, Any] = {}
    tilt_rows, case_rows, decomposition_rows = [], [], []
    case = years == 2022
    weekly_2022 = pd.DataFrame(
        dict(execution=pd.DatetimeIndex(data["execution"][case]).strftime("%Y-%m-%d"))
    )
    for name in policies_of(data):
        alloc = data[name + "::allocations"]
        net = paths[name]["net"]
        positions = paths[name]["positions"]
        l1 = float(intensity(alloc, np.broadcast_to(np.full(3, 1 / 3), alloc.shape)))
        entry: dict[str, Any] = dict(
            vertex_share=vertex_share(alloc),
            mean_sleeve_weights={s: float(alloc[:, i].mean()) for i, s in enumerate("ABC")},
            sleeve_weight_std={s: float(alloc[:, i].std(ddof=1)) for i, s in enumerate("ABC")},
            mean_asset_exposure={
                a: float(positions[:, i].mean()) for i, a in enumerate(asset_names)
            },
            SHY_cash_exposure=float(positions[:, asset_names.index("SHY")].mean()),
            l1_intensity_vs_anchor=l1,
            l1_intensity_placebo_percentile=float((null_l1 <= l1).mean() * 100),
            case2022=dict(
                **case_moves(alloc[case]),
                compounded_return=float(np.prod(1 + net[case]) - 1),
                compounded_return_minus_anchor=float(
                    np.prod(1 + net[case]) - np.prod(1 + anchor_net[case])
                ),
                mean_weekly_difference_vs_anchor=float((net[case] - anchor_net[case]).mean()),
            ),
        )
        weekly_2022[name] = net[case]
        if name != "anchor":
            weekly_2022[name + "_minus_anchor"] = net[case] - anchor_net[case]
            fixed = fold_means(alloc, years)
            mean_path = simulate_policy(
                fixed, sleeves, returns, data["execution"], data["exit"], config
            )["net"]
            entry["timing_tilt_full_path"] = decomposition(net, mean_path, anchor_net, rf, ann, lam)
            fold_mean_score = scores_of(mean_path, rf, config)
            entry["fold_mean_path"] = dict(
                sharpe=fold_mean_score[0],
                ceq=fold_mean_score[1],
                warning="each fold's OOS mean weights: descriptive, not tradable",
            )
            entry["hac_attribution_vs_anchor_on_SPY_excess"] = hac_attribution(
                net - anchor_net, spy_excess, 8, ann
            )
            for y in fold_years:
                m = years == y
                decomposition_rows.append(
                    dict(
                        policy=name,
                        scope=str(y),
                        **decomposition(net[m], mean_path[m], anchor_net[m], rf[m], ann, lam),
                    )
                )
                tilt_rows.append(
                    dict(
                        policy=name,
                        year=y,
                        **{s: float(fixed[m][0, i]) for i, s in enumerate("ABC")},
                        **{
                            f"tilt_{s}_vs_anchor": float(fixed[m][0, i] - anchor_alloc[m][0, i])
                            for i, s in enumerate("ABC")
                        },
                    )
                )
            decomposition_rows.append(
                dict(policy=name, scope="full_path", **entry["timing_tilt_full_path"])
            )
        case_rows.append(dict(policy=name, **entry["case2022"]))
        per_policy[name] = entry
    summary = dict(
        label=label,
        status="registered diagnostics (PROTOCOL section 6); descriptive, not inferential",
        conventions=dict(
            vertex="exact simplex vertex (simplex_vertex_mask), no tolerance",
            timing_tilt=(
                "aatc.evaluation.posthoc.decomposition: timing = policy - fold-mean path, "
                "tilt = fold-mean path - 1/N anchor; algebraic telescoping, not causal"
            ),
            fold_mean="aatc.evaluation.posthoc.fold_means by execution-year fold; not tradable",
            intensity="aatc.evaluation.posthoc.intensity: mean L1 sleeve distance to 1/3 anchor",
            intensity_null=(
                "aatc.evaluation.posthoc.placebo_intensities, registered AR(1) placebo seed"
            ),
            hac="aatc.evaluation.posthoc.hac_attribution, Bartlett lag 8, ann 52 (D-071)",
            case2022="aatc.evaluation.posthoc.case_moves on execution-year 2022 weeks",
        ),
        placebo_intensity_null_mean=float(null_l1.mean()),
        policies=per_policy,
    )
    tables = dict(
        timing_tilt=pd.DataFrame(decomposition_rows),
        fold_mean_tilt=pd.DataFrame(tilt_rows),
        case2022=pd.DataFrame(case_rows),
        case2022_weekly=weekly_2022,
    )
    return summary, tables


# --------------------------------------------------------------------------- Study 1


def load_study1(ledger: Ledger) -> dict[str, Any]:
    """Hash-verified isolated Study 1 read: final tables plus saved per-seed allocations only."""
    inventory = ledger.json(S1_FINAL / "artifacts.json")["sha256"]
    for name, expected in inventory.items():
        ledger.use(S1_FINAL / name, expected)
    primary = ledger.json(S1_FINAL / "primary.json")
    folder = ROOT / "results/runs" / primary["run_id"]
    completion = ledger.json(folder / "completion.json")
    pinned = completion["artifact_hashes"]
    years = completion["years"]
    folds, tests = [], []
    for year in years:
        record = ledger.json(
            folder / f"folds/{year}/complete.json", pinned[f"folds/{year}/complete.json"]
        )
        hashes = record["artifact_hashes"]
        folds.append(
            read_npz(
                ledger.use(folder / f"folds/{year}/allocations.npz", hashes["allocations.npz"])
            )
        )
        tests.append(read_npz(ledger.use(folder / f"folds/{year}/test.npz", hashes["test.npz"])))
    stitched = read_npz(ledger.use(folder / "stitched/data.npz", pinned["stitched/data.npz"]))
    saved = {
        name: read_npz(
            ledger.use(
                folder / f"stitched/returns/{name}.npz", pinned[f"stitched/returns/{name}.npz"]
            )
        )
        for name in (
            "linear_ensemble",
            "mlp_ensemble",
            "transformer_ensemble",
            "linear_flat_ensemble",
            "ew",
            "60_40",
            "spy",
        )
        if f"stitched/returns/{name}.npz" in pinned
    }
    weekly = pd.read_csv(S1_FINAL / "weekly_returns.csv")
    return dict(
        run_id=primary["run_id"],
        years=years,
        folds=folds,
        tests=tests,
        stitched=stitched,
        saved=saved,
        weekly=weekly,
    )


# --------------------------------------------------------------------------- outputs


def write_outputs(payloads: dict[str, Any], tables: dict[str, pd.DataFrame], force: bool) -> None:
    targets = [OUT / n for n in payloads] + [OUT / "tables" / f"{n}.csv" for n in tables]
    existing = [t for t in targets if t.exists()]
    if existing and not force:
        raise FileExistsError(f"outputs exist (use --force): {[str(e) for e in existing]}")
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for name, value in payloads.items():
        (OUT / name).write_text(
            json.dumps(clean(value), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    for name, table in tables.items():
        table.to_csv(OUT / "tables" / f"{name}.csv", index=False, lineterminator="\n")


def contrast_rows(group: str, items: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for key, c in items.items():
        for block, b in c["blocks"].items():
            rows.append(
                dict(
                    group=group,
                    contrast=key,
                    label=c["label"],
                    block=int(block),
                    block_role=b["block_role"],
                    delta_sharpe=c["delta_sharpe"],
                    sharpe_ci_low=b["ci95_sharpe"][0],
                    sharpe_ci_high=b["ci95_sharpe"][1],
                    p_centred_sharpe=b["p_centred_sharpe"],
                    delta_ceq=c["delta_ceq"],
                    ceq_ci_low=b["ci95_ceq"][0],
                    ceq_ci_high=b["ci95_ceq"][1],
                    p_centred_ceq=b["p_centred_ceq"],
                )
            )
    return rows


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("–", "-")).strip()


def main(force: bool = False) -> None:
    os.chdir(ROOT)  # frozen loaders resolve configs/ and data/ relative to the repository
    torch.set_num_threads(1)
    targets = [OUT / n for n in OUTPUT_FILES]
    if any(t.exists() for t in targets) and not force:
        raise FileExistsError("evaluation outputs already exist; rerun with --force to replace")
    ledger = Ledger()
    config, spec = load_protocol(), draft(ROOT)
    ledger.use(ROOT / "configs/protocol.yaml")
    ledger.use(ROOT / "configs/study2/protocol.yaml")
    ledger.use(ROOT / "configs/study2/protocol.lock")
    if config.training.lambda_ != spec["calibration"]["fixed_lambda"]:
        raise ValueError("bootstrap lambda and Study 2 fixed lambda must agree")
    seeds = list(spec["execution"]["seeds"])
    git = git_state()
    docs_text = {
        p: normalized(ledger.use(ROOT / p).read_text("utf-8"))
        for p in ("docs/study2/PROTOCOL.md", "docs/study2/DECISIONS.md")
    }
    for where, reason in WITHDRAWN_REASONS.items():
        if normalized(reason) not in docs_text[where.split(" ")[0]]:
            raise ValueError(f"withdrawal reason not found verbatim in {where}")
    audit_text = ledger.use(ROOT / "docs/study2/audit-claude.md").read_text("utf-8")
    if "7.5066" not in audit_text:
        raise ValueError("audit diagnosis of the -7.5066 gap not found")
    withdrawn = dict(
        A1b=dict(status="withdrawn: registered, not executed", reasons=WITHDRAWN_REASONS),
        A1c=dict(
            status="withdrawn: registered, not executed (dependent on A1b)",
            reasons=WITHDRAWN_REASONS,
        ),
    )

    # ---------------------------------------------------------------- A1a (released, D-067)
    release_hashes = ledger.json(A1A / "hashes.json")["sha256"]
    summary = ledger.json(A1A / "summary.json", release_hashes["summary.json"])
    if summary["release_label"] != A1A_LABEL or summary["evaluation_computed"]:
        raise ValueError("unexpected A1a release state")
    blocked = ledger.json(A1A_RAW / "BLOCKED.json", summary["blocked_sha256"])
    stitched_path = ledger.use(A1A / "stitched.npz", release_hashes["stitched.npz"])
    if summary["stitched_sha256"] != release_hashes["stitched.npz"]:
        raise ValueError("A1a stitched hash records disagree")
    a1a = read_arrays(ROOT, stitched_path, release_hashes["stitched.npz"])
    a1a_models = list(spec["runtime"]["models"])
    a1a_paths, a1a_checks = variant_paths(a1a, a1a_models, seeds, config)
    rf_recomputed = risk_free_like_finish_walk(spec, config, a1a)
    a1a_checks["rf_max_abs_diff_saved_vs_finish_walk_recompute"] = max_abs(a1a["rf"], rf_recomputed)
    if not np.array_equal(a1a["rf"], rf_recomputed):
        raise ValueError("saved A1a rf differs from the finish_walk alignment")
    rf = rf_recomputed
    a1a_assets = tuple(BASE_ASSETS)
    returns = a1a["anchor::returns"]
    days = float((a1a["exit"][-1] - a1a["execution"][0]) / np.timedelta64(1, "D"))
    T = len(rf)
    passive = {
        "spy": simulate_weights(passive_weights(T, "spy").numpy(), returns, config),
        "60_40": simulate_weights(passive_weights(T, "60_40").numpy(), returns, config),
        "equal_four_assets": simulate_weights(np.full((T, 4), 0.25), returns, config),
    }
    a1a_scores = {k: scores_of(p["net"], rf, config) for k, p in a1a_paths.items()}
    a1a_checks["scores_max_abs_diff_vs_BLOCKED"] = max(
        max_abs(a1a_scores[k], v) for k, v in blocked["scores"].items()
    )
    if set(blocked["scores"]) != set(a1a_scores):
        raise ValueError("A1a policy set differs from the frozen gate record")

    # Primary: Transformer ensemble minus 1/N anchor.
    src = "results/study2/releases/A1a-D067/stitched.npz"
    primary = contrast(
        a1a_paths["transformer"]["net"],
        a1a_paths["anchor"]["net"],
        rf,
        config,
        source=f"{src} keys transformer::net, anchor::net, rf",
        label="PRIMARY: A1a Transformer 5-seed ensemble minus equal three-sleeve (1/N) anchor",
    )
    descriptive_vs_anchor = {
        f"{name} - anchor": contrast(
            a1a_paths[name]["net"],
            a1a_paths["anchor"]["net"],
            rf,
            config,
            source=f"{src} keys {name}::net, anchor::net",
            label=f"descriptive: {name} minus 1/N anchor",
        )
        for name in policies_of(a1a)
        if name not in ("anchor", "transformer")
    }

    # ---------------------------------------------------------------- Study 1 (isolated read)
    s1 = load_study1(ledger)
    s1_checks: dict[str, Any] = {}
    sd = s1["stitched"]
    for key in ("decision", "execution", "exit"):
        same = np.array_equal(sd[key].astype("datetime64[ns]"), a1a[key].astype("datetime64[ns]"))
        s1_checks[f"{key}_dates_equal_A1a"] = same
        if not same:
            raise ValueError(f"Study 1 {key} dates differ from A1a; comparison not common-date")
    s1_q = np.concatenate([t["Q"] for t in s1["tests"]])
    s1_r = np.concatenate([t["R"] for t in s1["tests"]])
    s1_checks["fold_Q_R_equal_stitched"] = bool(
        np.array_equal(s1_q, sd["Q"]) and np.array_equal(s1_r, sd["R"])
    )
    s1_checks["Q_max_abs_diff_vs_A1a_sleeves"] = max_abs(sd["Q"], a1a["anchor::sleeves"])
    s1_checks["R_max_abs_diff_vs_A1a_returns"] = max_abs(sd["R"], returns)
    weekly = s1["weekly"]
    s1_checks["weekly_dates_equal_A1a"] = bool(
        (pd.to_datetime(weekly.execution).to_numpy() == a1a["execution"]).all()
    )
    s1_checks["risk_free_max_abs_diff_vs_A1a_rf"] = max_abs(weekly.risk_free.to_numpy(), rf)
    s1_checks["ew_sleeves_vs_A1a_anchor_net_max_abs_diff"] = max_abs(
        weekly.ew.to_numpy(), a1a_paths["anchor"]["net"]
    )
    s1_checks["spy_vs_A1a_passive_net_max_abs_diff"] = max_abs(
        weekly.spy.to_numpy(), passive["spy"]["net"]
    )
    s1_checks["60_40_vs_A1a_passive_net_max_abs_diff"] = max_abs(
        weekly["60_40"].to_numpy(), passive["60_40"]["net"]
    )
    kappa = config.costs.kappa_bps_primary / 10000
    s1_nets: dict[str, Array] = {}
    s1_alloc: dict[str, Array] = {}
    tenseed = [int(s.split("_")[-1]) for s in s1["folds"][0] if s.startswith("transformer_seed_")]
    for model in ("linear", "mlp", "transformer", "linear_flat"):
        ens10 = study1_ensemble(s1["folds"], model, sorted(tenseed))
        saved10 = np.concatenate([f[f"{model}_ensemble"] for f in s1["folds"]])
        net10 = replay(ens10, sd["Q"], sd["R"], kappa)
        s1_checks[f"{model}_10seed_alloc_bitwise_equal_saved"] = bool(
            np.array_equal(ens10, saved10)
        )
        s1_checks[f"{model}_10seed_net_max_abs_diff_vs_weekly_csv"] = max_abs(
            net10, weekly[f"{model}_ensemble"].to_numpy()
        )
        if f"{model}_ensemble" in s1["saved"]:
            s1_checks[f"{model}_10seed_net_max_abs_diff_vs_saved_npz"] = max_abs(
                net10, s1["saved"][f"{model}_ensemble"]["net_returns"]
            )
        if s1_checks[f"{model}_10seed_net_max_abs_diff_vs_weekly_csv"] > 1e-12:
            raise ValueError("10-seed recomputation does not reproduce Study 1; 5-seed refused")
        ens5 = study1_ensemble(s1["folds"], model, seeds)
        s1_alloc[f"{model}_5seed"] = ens5
        s1_nets[f"{model}_5seed"] = replay(ens5, sd["Q"], sd["R"], kappa)
        s1_nets[f"{model}_10seed"] = weekly[f"{model}_ensemble"].to_numpy()
    s1_nets["static_optimal"] = weekly["static_optimal"].to_numpy()
    s1_checks["tenseed_seeds"] = sorted(tenseed)
    s1_checks["matched_seeds"] = seeds

    # ---------------------------------------------------------------- Secondary Holm-26
    slot2 = contrast(
        a1a_paths["transformer"]["net"],
        s1_nets["transformer_5seed"],
        rf,
        config,
        source=(
            f"{src} transformer::net minus Study 1 run {s1['run_id']} folds/*/allocations.npz "
            "transformer_seed_0..4 -> seed_ensemble -> posthoc.replay (5 bp)"
        ),
        label=(
            "Holm-26 slot 2: A1a Transformer ensemble minus matched Study 1 seeds 0-4 "
            "Transformer ensemble"
        ),
    )
    family: list[dict[str, Any]] = []
    for i, name in enumerate(HOLM26_CONTRASTS, start=1):
        for endpoint in ("sharpe", "ceq"):
            live = i == LIVE_SLOT
            family.append(
                dict(
                    contrast_number=i,
                    contrast=name,
                    endpoint=endpoint,
                    executed=live,
                    p_unadjusted=(
                        float(slot2["blocks"]["8"][f"p_centred_{endpoint}"]) if live else 1.0
                    ),
                    status="executed" if live else "withdrawn/non-executed: p=1 (D-066/D-068)",
                )
            )
    adjusted = holm([row["p_unadjusted"] for row in family])
    for row, value in zip(family, adjusted, strict=True):
        row["p_holm26"] = value
    live_rows = [r for r in family if r["executed"]]
    a1a_vs_10 = contrast(
        a1a_paths["transformer"]["net"],
        s1_nets["transformer_10seed"],
        rf,
        config,
        source="results/final/weekly_returns.csv column transformer_ensemble (10-seed reference)",
        label="DESCRIPTIVE (not in family): A1a Transformer minus Study 1 10-seed A reference",
    )
    ladder_pairs = [
        ("diagnostic_static-0", "anchor"),
        ("linear", "diagnostic_static-0"),
        ("mlp", "linear"),
        ("transformer", "mlp"),
        ("linear_flat", "linear"),
    ]
    ladder = {
        f"{a} - {b}": contrast(
            a1a_paths[a]["net"],
            a1a_paths[b]["net"],
            rf,
            config,
            source=f"{src} keys {a}::net, {b}::net",
            label=f"DESCRIPTIVE ladder (not in family): {a} minus {b}",
        )
        for a, b in ladder_pairs
    }
    passive_contrasts = {}
    for name, path in passive.items():
        passive_contrasts[f"transformer - {name}"] = contrast(
            a1a_paths["transformer"]["net"],
            path["net"],
            rf,
            config,
            source=f"{src} transformer::net; passive_weights('{name}') via bound simulator",
            label=f"DESCRIPTIVE (not in family): Transformer ensemble minus {name}",
        )
        passive_contrasts[f"{name} - anchor"] = contrast(
            path["net"],
            a1a_paths["anchor"]["net"],
            rf,
            config,
            source=f"{src} anchor::net; passive '{name}' via bound simulator",
            label=f"DESCRIPTIVE (not in family): {name} minus 1/N anchor",
        )
    a1a_levels = {
        name: levels(a1a_paths[name], rf, config, days, a1a_assets, a1a[name + "::allocations"])
        for name in policies_of(a1a)
    }
    a1a_levels.update(
        {f"passive_{n}": levels(p, rf, config, days, a1a_assets, None) for n, p in passive.items()}
    )
    for model in ("linear", "mlp", "transformer", "linear_flat"):
        _, sim = engine(4, 3)
        a = s1_alloc[f"{model}_5seed"]
        res = sim(torch.tensor(np.einsum("tk,tki->ti", a, sd["Q"])), torch.tensor(sd["R"]), kappa)
        s1_checks[f"{model}_5seed_bound_sim_vs_replay_max_abs_diff"] = max_abs(
            res.net_returns.numpy(), s1_nets[f"{model}_5seed"]
        )
        a1a_levels[f"study1_{model}_5seed"] = levels(
            dict(
                net=s1_nets[f"{model}_5seed"],
                turnover=res.turnover.numpy(),
                costs=res.costs.numpy(),
                positions=np.einsum("tk,tki->ti", a, sd["Q"]),
            ),
            rf,
            config,
            days,
            a1a_assets,
            a,
        )
    for model in ("linear", "mlp", "transformer", "linear_flat"):
        saved = s1["saved"].get(f"{model}_ensemble")
        if saved is not None:
            a10 = np.concatenate([f[f"{model}_ensemble"] for f in s1["folds"]])
            a1a_levels[f"study1_{model}_10seed"] = levels(
                dict(
                    net=saved["net_returns"],
                    turnover=saved["turnover"],
                    costs=saved["costs"],
                    positions=np.einsum("tk,tki->ti", a10, sd["Q"]),
                ),
                rf,
                config,
                days,
                a1a_assets,
                a10,
            )

    # ---------------------------------------------------------------- Placebo / hard stop 4
    a1a_null, a1a_susp, a1a_ranks = placebo(a1a, rf, config, a1a_scores)
    a1a_placebo = dict(
        percentiles=a1a_ranks,
        suspicious=a1a_susp,
        max_abs_diff_percentiles_vs_BLOCKED=max(
            abs(a1a_ranks[k] - v) for k, v in blocked["placebo_percentiles"].items()
        ),
        percentile_keys_equal_BLOCKED=set(a1a_ranks) == set(blocked["placebo_percentiles"]),
        suspicious_equal_BLOCKED=(
            set(a1a_susp) == set(blocked["suspicious"])
            and all(a1a_susp[k] == v for k, v in blocked["suspicious"].items())
        ),
        null_mean=a1a_null.mean(axis=0),
        source="bind(placebo_null) exactly as production.finish_walk; suspicious_metrics()",
    )

    # ---------------------------------------------------------------- K (EWC)
    k_done = ledger.json(K_RUN / "DONE.json")
    k_summary = ledger.json(K_RUN / "summary.json")
    k_stitched = ledger.use(K_RUN / "stitched.npz", k_done["stitched_sha256"])
    kd = read_arrays(ROOT, k_stitched, k_done["stitched_sha256"])
    eligibility = {t: ledger.json(ELIGIBILITY / f"{t}-verdict.json") for t in ("EWU", "EWC")}
    eligibility["EWJ"] = ledger.json(ELIGIBILITY / "archive/EWJ-failed-check.json")
    k_unit = ledger.json(K_RUN / "units/2013-diagnostic-static/complete.json")
    k_assets = tuple(k_unit["unit"]["confirmation_asset_order"])
    if k_unit["unit"]["confirmation_ticker"] != "EWC" or k_assets[:4] != BASE_ASSETS:
        raise ValueError("unexpected K asset binding")
    k_models = list(spec["confirmation"]["models"])
    k_paths, k_checks = variant_paths(kd, k_models, seeds, config)
    k_rf = risk_free_like_finish_walk(spec, config, kd)
    k_checks["rf_max_abs_diff_saved_vs_finish_walk_recompute"] = max_abs(kd["rf"], k_rf)
    k_checks["dates_equal_A1a"] = all(
        np.array_equal(kd[k], a1a[k]) for k in ("decision", "execution", "exit")
    )
    if not np.array_equal(kd["rf"], k_rf):
        raise ValueError("saved K rf differs from finish_walk alignment")
    k_scores = {k: scores_of(p["net"], k_rf, config) for k, p in k_paths.items()}
    k_checks["summary_json_equals_DONE_json"] = k_summary == k_done
    k_checks["scores_max_abs_diff_vs_DONE"] = max(
        max_abs(k_scores[k], v) for k, v in k_done["scores"].items()
    )
    k_contrasts = {
        f"{m} - anchor": contrast(
            k_paths[m]["net"],
            k_paths["anchor"]["net"],
            k_rf,
            config,
            source=f"results/study2/runs/K/stitched.npz keys {m}::net, anchor::net, rf",
            label=(
                "K REGISTERED (Holm-2): Transformer ensemble minus K anchor"
                if m == "transformer"
                else f"K diagnostic: {m} minus K anchor"
            ),
        )
        for m in policies_of(kd)
        if m != "anchor"
    }
    kt = k_contrasts["transformer - anchor"]
    k_checks["primary_CI_max_abs_diff_vs_DONE"] = max_abs(
        [
            [kt["blocks"]["8"]["ci95_sharpe"][0], kt["blocks"]["8"]["ci95_ceq"][0]],
            [kt["blocks"]["8"]["ci95_sharpe"][1], kt["blocks"]["8"]["ci95_ceq"][1]],
        ],
        k_done["primary_CI"],
    )
    k_p = [kt["blocks"]["8"]["p_centred_sharpe"], kt["blocks"]["8"]["p_centred_ceq"]]
    k_holm = holm(k_p)
    supported = kt["delta_sharpe"] > 0 and kt["delta_ceq"] > 0 and max(k_holm) <= 0.05
    k_null, k_susp, k_ranks = placebo(kd, k_rf, config, k_scores)
    k_placebo = dict(
        percentiles=k_ranks,
        suspicious=k_susp,
        max_abs_diff_percentiles_vs_DONE=max(
            abs(k_ranks[k] - v) for k, v in k_done["placebo_percentiles"].items()
        ),
        percentile_keys_equal_DONE=set(k_ranks) == set(k_done["placebo_percentiles"]),
        suspicious_equal_DONE=k_susp == k_done["suspicious"],
        null_max_abs_diff_vs_stitched_placebo_estimands=max_abs(k_null, kd["placebo_estimands"]),
        null_mean=k_null.mean(axis=0),
        source="bind(placebo_null) exactly as production.finish_walk; suspicious_metrics()",
    )
    k_days = float((kd["exit"][-1] - kd["execution"][0]) / np.timedelta64(1, "D"))
    k_levels = {
        name: levels(k_paths[name], k_rf, config, k_days, k_assets, kd[name + "::allocations"])
        for name in policies_of(kd)
    }

    # ---------------------------------------------------------------- Diagnostics
    a1a_spy_excess = passive["spy"]["net"] - rf
    k_spy = simulate_weights(
        np.eye(len(k_assets))[[k_assets.index("SPY")] * len(k_rf)], kd["anchor::returns"], config
    )
    a1a_diag, a1a_tables = diagnostics(
        a1a, a1a_paths, rf, config, a1a_spy_excess, a1a_assets, A1A_LABEL
    )
    k_diag, k_tables = diagnostics(
        kd, k_paths, k_rf, config, k_spy["net"] - k_rf, k_assets, K_LABEL
    )

    # ---------------------------------------------------------------- Forecaster
    fc_done = ledger.json(FORECAST / "DONE.json")
    units = []
    for year in range(
        spec["forecast_evaluation"]["years"][0], spec["forecast_evaluation"]["years"][1] + 1
    ):
        record = ledger.json(FORECAST / f"units/{year}/complete.json")
        units.append(
            read_arrays(
                ROOT,
                ledger.use(FORECAST / f"units/{year}/arrays.npz", record["arrays_sha256"]),
                record["arrays_sha256"],
            )
        )
    recomputed = summarize(units, spec)

    def table_diff(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> float:
        if len(a) != len(b):
            raise ValueError("forecast table lengths differ")
        diffs = [
            abs(float(x[k]) - float(y[k]))
            for x, y in zip(a, b, strict=True)
            for k in x
            if isinstance(x[k], float)
        ]
        if any(
            {k: v for k, v in x.items() if not isinstance(v, float)}
            != {k: v for k, v in y.items() if not isinstance(v, float)}
            for x, y in zip(a, b, strict=True)
        ):
            raise ValueError("forecast table labels differ")
        return max(diffs)

    fc_checks = dict(
        scores_max_abs_diff=table_diff(recomputed["scores"], fc_done["scores"]),
        annual_scores_max_abs_diff=table_diff(
            recomputed["annual_scores"], fc_done["annual_scores"]
        ),
        tests_max_abs_diff=table_diff(recomputed["tests"], fc_done["tests"]),
    )
    holm_recheck = holm([t["p"] for t in fc_done["tests"]])
    fc_checks["holm12_max_abs_diff_vs_DONE"] = max(
        abs(a - t["Holm_p"]) for a, t in zip(holm_recheck, fc_done["tests"], strict=True)
    )
    floor = spec["risk"]["variance_floor"]
    dm_recheck = []
    for asset in spec["forecast_evaluation"]["assets"]:
        y = np.concatenate([u[asset + "::realized"] for u in units])
        logs = {
            m: np.log(np.maximum(np.concatenate([u[asset + "::" + m] for u in units]), floor))
            for m in ("LSTM", "EWMA", "HAR-RV")
        }
        for method in ("LSTM", "EWMA"):
            for loss in spec["forecast_evaluation"]["metrics"]:
                if loss == "QLIKE":
                    f = np.concatenate([u[asset + "::" + method] for u in units])
                    h = np.concatenate([u[asset + "::HAR-RV"] for u in units])
                    d = qlike(y, f, floor) - qlike(y, h, floor)
                else:
                    ly = np.log(np.maximum(y, floor))
                    d = (ly - logs[method]) ** 2 - (ly - logs["HAR-RV"]) ** 2
                dm_recheck.append(
                    dict(
                        asset=asset,
                        method=method,
                        loss=loss,
                        **dm_test(d, spec["forecast_evaluation"]["DM_HAC_lag"]),
                    )
                )
    fc_checks["explicit_dm_test_max_abs_diff_vs_DONE"] = max(
        abs(a[k] - b[k])
        for a, b in zip(dm_recheck, fc_done["tests"], strict=True)
        for k in ("mean_loss_difference", "HAC_SE", "p")
    )
    fc_checks["explicit_dm_labels_match"] = all(
        (a["asset"], a["method"], a["loss"]) == (b["asset"], b["method"], b["loss"])
        for a, b in zip(dm_recheck, fc_done["tests"], strict=True)
    )
    aggregate = []
    for method in ("LSTM", "EWMA", "HAR-RV"):
        rows = [r for r in fc_done["scores"] if r["method"] == method]
        aggregate.append(
            dict(
                method=method,
                equal_asset_QLIKE=float(np.mean([r["QLIKE"] for r in rows])),
                equal_asset_MSE_log_variance=float(np.mean([r["MSE-log-variance"] for r in rows])),
            )
        )
    tests_out = [
        {
            **t,
            "direction": (
                "competitor lower mean loss than HAR-RV"
                if t["mean_loss_difference"] < 0
                else "HAR-RV lower mean loss than competitor"
            ),
            "holm12_reject_at_0.05": t["Holm_p"] <= 0.05,
        }
        for t in fc_done["tests"]
    ]

    # ---------------------------------------------------------------- Assemble outputs
    common = dict(git=git, design_disclosure=DESIGN_DISCLOSURE)
    a1a_inputs = ledger.subset(
        ("results/study2/releases/A1a-D067", "results/study2/runs/A1a", "configs", "docs")
    )
    primary_live = primary["blocks"]["8"]
    payloads: dict[str, Any] = {
        "primary.json": dict(
            **common,
            variant="A1a",
            label=A1A_LABEL,
            status=(
                "registered primary (D-066): A1a Transformer ensemble minus its equal "
                "three-sleeve anchor; inherited paired stationary bootstrap"
            ),
            hard_stop_4_record=dict(
                frozen_gate_passed=blocked["passed"],
                suspicious=blocked["suspicious"],
                reason=blocked["reason"],
                source="results/study2/runs/A1a/BLOCKED.json",
            ),
            primary=primary,
            primary_registered_summary=dict(
                delta_sharpe=primary["delta_sharpe"],
                delta_sharpe_ci95_block8=primary_live["ci95_sharpe"],
                p_centred_sharpe_block8=primary_live["p_centred_sharpe"],
                delta_ceq=primary["delta_ceq"],
                delta_ceq_ci95_block8=primary_live["ci95_ceq"],
                p_centred_ceq_block8=primary_live["p_centred_ceq"],
            ),
            descriptive_vs_anchor=descriptive_vs_anchor,
            scores={k: v for k, v in a1a_scores.items()},
            checks=a1a_checks,
            withdrawn=withdrawn,
            inputs_sha256=a1a_inputs,
        ),
        "secondary.json": dict(
            **common,
            label=A1A_LABEL,
            holm26=dict(
                alpha=spec["secondary"]["alpha"],
                family_size=spec["secondary"]["family_size"],
                rule=(
                    "Holm over all 26 endpoint slots; only slot 2 executed; the other 24 keep "
                    "p=1 (withdrawn/non-executed, never repurposed); p from block 8"
                ),
                slots=family,
                live=live_rows,
                slot2_contrast=slot2,
            ),
            study1_matched_definition=(
                "Study 1 run seeds 0-4 per-seed sleeve allocations (folds/<year>/allocations.npz) "
                "averaged by aatc.training.trainer.seed_ensemble per fold, stitched, then "
                "aatc.evaluation.posthoc.replay (shared simulator, 5 bp); validated by the "
                "identical procedure on seeds 0-9 reproducing the saved 10-seed ensemble"
            ),
            study1_checks=s1_checks,
            descriptive=dict(
                note="DESCRIPTIVE ONLY: CI and unadjusted centred p; not in any Holm family",
                a1a_vs_study1_10seed=a1a_vs_10,
                ladder=ladder,
                passive=passive_contrasts,
            ),
            levels=a1a_levels,
            withdrawn=withdrawn,
            inputs_sha256=ledger.subset(
                ("results/study2/releases", "results/final", "results/runs", "configs", "docs")
            ),
        ),
        "K.json": dict(
            **common,
            variant="K",
            label=K_LABEL,
            asset_order=list(k_assets),
            eligibility=dict(
                EWJ=eligibility["EWJ"],
                EWU=dict(
                    passed=eligibility["EWU"]["passed"],
                    failed_check=eligibility["EWU"]["failed_check"],
                ),
                EWC=dict(
                    passed=eligibility["EWC"]["passed"],
                    failed_check=eligibility["EWC"]["failed_check"],
                ),
                source=(
                    "results/study2/eligibility/D072/*-verdict.json, archive/EWJ-failed-check.json"
                ),
            ),
            registered_family=dict(
                contrast="Transformer ensemble minus K anchor",
                endpoints=["sharpe", "ceq"],
                p_centred_block8=k_p,
                p_holm2=k_holm,
                family_size=spec["confirmation"]["Holm_family_size"],
            ),
            verdict=dict(
                result="support" if supported else "mixed/no support",
                rule=(
                    "PROTOCOL section 9 as adapted by D-066/D-068 (one market): support requires "
                    "positive estimates and Holm-adjusted p<=.05 on both Transformer endpoints; "
                    "Linear diagnostic only"
                ),
                transformer_delta_sharpe=kt["delta_sharpe"],
                transformer_delta_ceq=kt["delta_ceq"],
                both_positive=bool(kt["delta_sharpe"] > 0 and kt["delta_ceq"] > 0),
                both_adjusted_p_le_05=bool(max(k_holm) <= 0.05),
            ),
            contrasts=k_contrasts,
            placebo=k_placebo,
            scores=k_scores,
            levels=k_levels,
            checks=k_checks,
            inputs_sha256=ledger.subset(("results/study2/runs/K", "results/study2/eligibility")),
        ),
        "forecaster.json": dict(
            **common,
            status="optional registered secondary (D-066); Holm-12 family",
            policy_input=False,
            policy_note=(
                "No policy used the LSTM: the HAR-RV fallback stands (synthetic forecaster "
                "control failed before freeze); A1a/K use no risk input at all"
            ),
            historical_gap_diagnosis=FORECAST_AUDIT_TEXT,
            recorded_policy_input=fc_done["policy_input"],
            recorded_interpretation=fc_done["interpretation"],
            scores=fc_done["scores"],
            equal_asset_aggregate=aggregate,
            annual_scores=fc_done["annual_scores"],
            tests=tests_out,
            recheck=fc_checks,
            source="results/study2/runs/forecaster-evaluation/DONE.json; units/<year>/arrays.npz",
            inputs_sha256=ledger.subset(("results/study2/runs/forecaster-evaluation", "docs")),
        ),
        "diagnostics.json": dict(
            **common,
            A1a=dict(placebo=a1a_placebo, **a1a_diag),
            K=dict(placebo=k_placebo, **k_diag),
            inputs_sha256=ledger.subset(("results/study2", "configs")),
        ),
    }
    tables: dict[str, pd.DataFrame] = {}
    tables["contrasts"] = pd.DataFrame(
        contrast_rows("A1a primary", {"transformer - anchor": primary})
        + contrast_rows("A1a descriptive vs anchor", descriptive_vs_anchor)
        + contrast_rows("A1a Holm-26 slot 2", {"transformer - study1 5seed": slot2})
        + contrast_rows(
            "A1a descriptive vs Study1 10seed", {"transformer - study1 10seed": a1a_vs_10}
        )
        + contrast_rows("A1a descriptive ladder", ladder)
        + contrast_rows("A1a descriptive passive", passive_contrasts)
        + contrast_rows("K", k_contrasts)
    )
    tables["holm26"] = pd.DataFrame(family)
    tables["levels_A1a"] = pd.DataFrame([dict(policy=k, **v) for k, v in a1a_levels.items()])
    tables["levels_K"] = pd.DataFrame([dict(policy=k, **v) for k, v in k_levels.items()])
    tables["placebo_percentiles"] = pd.DataFrame(
        [
            dict(variant="A1a", key=k, percentile=v, recorded=blocked["placebo_percentiles"].get(k))
            for k, v in a1a_ranks.items()
        ]
        + [
            dict(variant="K", key=k, percentile=v, recorded=k_done["placebo_percentiles"].get(k))
            for k, v in k_ranks.items()
        ]
    )
    for prefix, diag, tbl in (("A1a", a1a_diag, a1a_tables), ("K", k_diag, k_tables)):
        tables[f"diagnostics_{prefix}"] = pd.DataFrame(
            [
                dict(
                    policy=name,
                    vertex_share=e["vertex_share"],
                    **{f"mean_{s}": w for s, w in e["mean_sleeve_weights"].items()},
                    **{f"exposure_{a}": w for a, w in e["mean_asset_exposure"].items()},
                    l1_intensity=e["l1_intensity_vs_anchor"],
                    l1_intensity_placebo_percentile=e["l1_intensity_placebo_percentile"],
                    **{k: v for k, v in e.get("timing_tilt_full_path", {}).items()},
                    **{
                        f"hac_{k}": v
                        for k, v in e.get("hac_attribution_vs_anchor_on_SPY_excess", {}).items()
                    },
                )
                for name, e in diag["policies"].items()
            ]
        )
        for name, frame in tbl.items():
            tables[f"{name}_{prefix}"] = frame
    tables["forecaster_scores"] = pd.DataFrame(fc_done["scores"])
    tables["forecaster_annual"] = pd.DataFrame(fc_done["annual_scores"])
    tables["forecaster_tests"] = pd.DataFrame(tests_out)
    write_outputs(payloads, tables, force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    main(parser.parse_args().force)
