"""Paired walk-forward decisions and the persistent champion history."""

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_protocol
from . import experiment


ROOT = Path(__file__).resolve().parents[2]
NUMERIC_TIE = 1e-9  # annual CE differences up to this size are rounding noise (a tie), not a fold win


class LadderError(ValueError):
    """A proposed comparison violates the frozen ladder."""


class NoOpStep(LadderError):
    """The step's change cannot affect the champion's model class, so tuning it is pointless."""

    def __init__(self, step, reason):
        super().__init__(f"{step} refused, not applicable: {reason}")
        self.step, self.reason = step, reason


NO_EFFECT = 1e-12  # largest weight difference that still counts as "no effect"


def protocol():
    """The frozen protocol as a dict."""
    p = load_protocol(protocol_path())
    if experiment.dry_chain():
        p["tuning"].update(n_configs=2, shortlist=1, stage1_seeds=[0], stage2_seeds=[0])
        p["tuning"]["common_search"]["updates"]["values"] = [3, 8]
    return p


def protocol_path():
    return experiment.config_dir(ROOT) / "protocol.yaml"


def results_root():
    return experiment.results_dir(ROOT)


def step_config(step):
    """Load configs/<step>.yaml; refuses steps that are not in the ladder."""
    if step not in protocol()["ladder"]["order"]:
        raise LadderError(f"Unknown ladder step {step!r}")
    return load_protocol(experiment.config_dir(ROOT) / f"{step}.yaml")


def directory(step, dry_run=False):
    """Output directory of a step (dry runs go to results/dryrun)."""
    base = results_root()
    return (base / "dryrun" if dry_run and not experiment.dry_chain() else base) / step


def selection_sha256(step, dry_run=False):
    """SHA-256 of a step's selection.json bytes (stored in results/ladder.csv when the step is decided)."""
    return hashlib.sha256((directory(step, dry_run) / "selection.json").read_bytes()).hexdigest()


def selection(step, dry_run=False, *, verify=True):
    """A step's selection.json: spec, configurations per target and outer fold scores.

    For a decided step the file must match the sha256 recorded in results/ladder.csv; a decided
    (root, kept or reverted) row without a recorded digest is refused as well.
    """
    path = directory(step, dry_run) / "selection.json"
    data = path.read_bytes()
    if verify and not dry_run:
        rows = history()
        if len(rows) and (rows.step == step).any():
            row = rows.loc[rows.step == step].iloc[0]
            recorded = row.get("selection_sha256", "")
            recorded = "" if pd.isna(recorded) else str(recorded).strip()
            if row["decision"] in ("root", "kept", "reverted") and not recorded:
                raise LadderError(f"results/ladder.csv records no selection sha256 for the decided step {step}; "
                                  f"restore results/ladder.csv from git or record an amendment.")
            if recorded and recorded != hashlib.sha256(data).hexdigest():
                raise LadderError(f"{path} differs from the version decided in results/ladder.csv "
                                  f"(sha256 {recorded[:12]}); restore it from git or record an amendment.")
    return json.loads(data.decode("utf-8"))


def resolve_spec(step_cfg: dict, champion_spec: dict) -> dict:
    """The root spec, or the champion spec with the step's patch applied."""
    if "spec" in step_cfg:
        return dict(step_cfg["spec"])
    return {**champion_spec, **step_cfg["patch"]}


def _changes(before, after):
    return {k: [before.get(k), after.get(k)] for k in sorted(before.keys() | after.keys())
            if k not in before or k not in after or before[k] != after[k]}


def one_change_check(champion_spec: dict, challenger_spec: dict) -> None:
    """Raise unless exactly one spec key differs between champion and challenger."""
    changes = _changes(champion_spec, challenger_spec)
    if len(changes) != 1:
        raise LadderError(f"Expected exactly one changed spec key, found {list(changes)}")


def history():
    """Decisions so far (results/ladder.csv), empty before the first one."""
    path = results_root() / "ladder.csv"
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame()


def predecessor(step, *, require=True):
    """Latest earlier step that is the champion; with require=True every earlier step must be decided."""
    order = protocol()["ladder"]["order"]
    earlier = order[:order.index(step)]
    rows = history()
    decided = set(rows.step) if len(rows) else set()
    missing = [s for s in earlier if s not in decided]
    if require and missing:
        raise LadderError(f"Decide {', '.join(missing)} before {step}")
    for s in reversed(earlier):
        if s in decided and rows.loc[rows.step == s, "decision"].item() in ("root", "kept"):
            return s
    return None


def current_champion() -> tuple[str | None, dict]:
    """(step, spec) of the latest root or kept step."""
    rows = history()
    if len(rows):
        winners = rows[rows.decision.isin(["root", "kept"])]
        if len(winners):
            step = winners.iloc[-1].step
            return step, selection(step)["spec"]
    return None, {}


def final_champion():
    """The champion once every step is decided, as required before the final test."""
    rows = history()
    decided = set(rows.step) if len(rows) else set()
    pending = [s for s in protocol()["ladder"]["order"] if s not in decided]
    if pending:
        raise LadderError(f"Decide {', '.join(pending)} before the one-time final test")
    return current_champion()


def check_effect(step_cfg: dict, parent: dict, challenger_spec: dict, p: dict) -> None:
    """Refuse a step whose change has no effect on the champion's model class.

    1. A seed ensemble of a linear model equals one fit (linear fits do not depend on the seed).
    2. A feature change must alter the portfolio weights of a probe model of the challenger's class
       with non-zero parameters (new feature columns zeroed, or the changed features swapped back).
       Market-state features are constant across industries, so they cancel in a linear softmax.
    """
    step, spec = step_cfg["step"], parent["spec"]
    changes = _changes(spec, challenger_spec)
    linear = challenger_spec.get("model.kind") == "linear"
    if challenger_spec.get("strategy.ensemble", 1) != 1 and spec.get("model.kind") == "linear":
        raise NoOpStep(step, "a seed ensemble of a linear model is identical to one fit "
                             "(linear fits do not depend on the seed)")
    if any(key.startswith("features.") for key in changes):
        from . import tune
        if tune.feature_effect(step_cfg, parent, challenger_spec, p) < NO_EFFECT:
            raise NoOpStep(step, "no effect under a " + ("linear softmax model (features constant across "
                           "industries cancel in the softmax)" if linear else "model of this class"))


def _regime_dependent(step):
    """True/False from the step's regime_check.csv ("" when the step has no such output)."""
    path = directory(step) / "regime_check.csv"
    if not path.exists():
        return ""
    table = pd.read_csv(path)
    return bool(table.regime_dependent.any()) if len(table) else ""


def _save(rows, row):
    p = protocol()["ladder"]
    if len(rows):
        rows = rows[rows.step != row["step"]]
    rows = pd.concat([rows, pd.DataFrame([row])], ignore_index=True)
    rows = rows.sort_values("step", key=lambda s: s.map(p["order"].index))
    path = results_root() / "ladder.csv"
    tmp = path.with_suffix(".csv.tmp")
    rows.to_csv(tmp, index=False)
    _update_document(rows)
    _plot(rows)
    tmp.replace(path)


def record_not_applicable(step: str, reason: str) -> dict:
    """Record a refused no-op step: the champion stays, nothing is tuned or run."""
    p = protocol()["ladder"]
    rows = history()
    later = [s for s in p["order"][p["order"].index(step) + 1:] if len(rows) and s in rows.step.values]
    if later:
        raise LadderError(f"Cannot record {step} after later decisions: {', '.join(later)}")
    prior = predecessor(step)
    if prior is None:
        raise LadderError(f"{step} needs a decided model champion")
    parent = selection(prior)
    values = [float(v) for v in parent["fold_val_ce"]]
    row = dict(step=step, champion_before=prior, challenger_spec_change="{}", decision="not applicable",
               mean_ce_challenger=float(np.mean(values)), mean_ce_champion=float(np.mean(values)),
               mean_ce_1n=float(np.mean(selection(p["order"][0])["fold_val_ce"])),
               median_ce_challenger=float(np.median(values)), fold_wins=0,
               mean_fold_diff=0.0, t_stat=0.0, folds_json=json.dumps(values), n_configs_step=0, n_candidates=0,
               n_configs_total=int(max([parent["n_configs_total"], *rows.n_configs_total.astype(float)])),
               date=date.today().isoformat(), reason=reason, selection_sha256="")
    _save(rows, row)
    return row


def _update_document(rows):
    if experiment.dry_chain():
        return
    path = ROOT / "docs/DECISIONS.md"
    doc = path.read_text(encoding="utf-8")
    start, end = "<!-- LADDER-AUTO-START -->", "<!-- LADDER-AUTO-END -->"
    if experiment.v2():
        start, end = "<!-- ITER2-AUTO-START -->", "<!-- ITER2-AUTO-END -->"
    before, marker, rest = doc.partition(start)
    _, closing, after = rest.partition(end)
    if not marker or not closing:
        raise LadderError("Missing ladder markers in docs/DECISIONS.md")
    lines = ["| Step | Compared with | Decision | Mean outer annual CE | Fold wins | Mean paired difference | Paired t |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in rows.itertuples():
        label = row.decision
        if label == "reverted":
            label += f". {row.step} did not help after costs."
        elif label == "not applicable":
            label += f": {row.reason}. Not run."
        if str(getattr(row, "regime_dependent", "")) == "True":
            label += " Regime-dependent: the edge changes sign without 2008 or 2020."
        diff = getattr(row, "mean_fold_diff", float("nan"))
        diff = f"{float(diff):.6g}" if pd.notna(diff) and diff != "" else ""
        t = getattr(row, "t_stat", "")
        t = f"{float(t):.3g}" if t != "" and pd.notna(t) else ""
        lines.append(f"| {row.step} | {row.champion_before} | {label} | "
                     f"{row.mean_ce_challenger:.6g} | {row.fold_wins} | {diff} | {t} |")
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(before + start + "\n\n" + "\n".join(lines) + "\n\n" + end + after,
                   encoding="utf-8")
    tmp.replace(path)


def paired_t(differences) -> float:
    """t-statistic of the paired fold differences (0 when they do not vary)."""
    d = np.asarray(differences, dtype=float)
    sd = d.std(ddof=1) if len(d) > 1 else 0.
    return float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else 0.


def decide(step: str) -> dict:
    """Keep the challenger iff the mean paired outer difference (challenger - champion) is at least
    keep_rule.min_mean_diff (annual net CE; 0.001 = 10 bp/yr) AND it wins (strictly higher CE) in at
    least keep_rule.min_fold_wins paired outer folds (difference > NUMERIC_TIE), AND the paired
    t-statistic is at least keep_rule.min_t_stat; otherwise the champion stays.
    Ladder order defines simplicity (fewer features, linear before MLP).
    L0 records the floor and L1 starts the model line regardless of its score.
    """
    p = protocol()["ladder"]
    rows = history()
    if len(rows):
        later = [s for s in p["order"][p["order"].index(step) + 1:] if s in rows.step.values]
        if later:
            raise LadderError(f"Cannot decide {step} after later decisions: {', '.join(later)}")
    prior = predecessor(step)
    candidate = selection(step)  # re-deciding must not bless an edited selection.json
    parent = selection(prior) if prior else candidate
    values = np.asarray(candidate["fold_val_ce"], dtype=float)
    reference = np.asarray(parent["fold_val_ce"], dtype=float)
    if (values.ndim != 1 or not len(values) or values.shape != reference.shape
            or not np.isfinite([values, reference]).all()):
        raise LadderError("Expected finite CE values on the same folds")
    for key in ("validation_blocks", "seeds"):
        if key in candidate and key in parent and candidate[key] != parent[key]:
            raise LadderError(f"Cannot pair challenger and champion with different {key}")
    # A win needs more than floating-point noise: two policies that are both 1/N (or otherwise identical
    # up to rounding, e.g. built from a different start year) must tie, not count as a win.
    wins = int((values > reference + NUMERIC_TIE).sum())
    mean_diff = float(np.mean(values - reference))
    t_stat = paired_t(values - reference)
    decision = "root"
    changes = _changes(parent["spec"], candidate["spec"])
    if prior and step != p["root"]:
        if candidate.get("champion_before", prior) != prior:
            raise LadderError("Selection was trained against a different champion")
        one_change_check(parent["spec"], candidate["spec"])
        rule = p["keep_rule"]
        decision = "kept" if (wins >= rule["min_fold_wins"] and mean_diff >= rule["min_mean_diff"]
                              and t_stat >= rule["min_t_stat"]) else "reverted"
    floor = selection(p["order"][0])["fold_val_ce"]
    row = dict(step=step, champion_before=prior or "", challenger_spec_change=json.dumps(changes),
               decision=decision, mean_ce_challenger=float(np.mean(values)), mean_ce_champion=float(np.mean(reference)),
               mean_ce_1n=float(np.mean(floor)), median_ce_challenger=float(np.median(values)),
               fold_wins=wins, mean_fold_diff=mean_diff, t_stat=t_stat,
               folds_json=json.dumps(values.tolist()),
               n_configs_step=candidate["n_configs_step"], n_configs_total=candidate["n_configs_total"],
               n_candidates=candidate["n_candidates"],
               date=date.today().isoformat(), reason="", regime_dependent=_regime_dependent(step),
               selection_sha256=selection_sha256(step))
    _save(rows, row)
    return row


def _plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    path = []
    for i, row in enumerate(rows.itertuples()):
        vals = json.loads(row.folds_json)
        mid = row.mean_ce_challenger
        kept = row.decision in ("root", "kept")
        path.append(mid if kept or not path else path[-1])
        ax.errorbar(i, mid, yerr=[[max(0, mid-min(vals))], [max(0, max(vals)-mid)]],
                    fmt="o", color="tab:blue", mfc="tab:blue" if kept else "white", capsize=4)
    ax.plot(range(len(rows)), path, color="tab:blue", drawstyle="steps-post", label="Champion")
    ax.axhline(rows.iloc[0].mean_ce_1n, color="gray", ls="--", label="1/N")
    ax.set(xticks=range(len(rows)), xticklabels=rows.step, ylabel="Mean outer annual net CE")
    ax.legend()
    fig.tight_layout()
    output = results_root() / "ladder.png"
    tmp = output.with_suffix(".png.tmp")
    fig.savefig(tmp, format="png")
    plt.close(fig)
    tmp.replace(output)
    return output
