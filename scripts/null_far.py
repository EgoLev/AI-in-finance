"""False-acceptance rate (FAR) of the pre-registered keep rule on a null challenger.

The champion L1 is tuned once through the real nested pipeline (tune.run_step + ladder.decide). Each
replicate then adds one pure-noise feature column (spec key ``features.noise: <seed>``, a fresh iid N(0,1)
column per seed) as step L3 and runs the same pipeline and the same decision rule. The share of
replicates the rule keeps is the FAR; a useless feature should be kept at most rarely.

Everything runs in a temporary project root (configs, DECISIONS.md and the data ZIP are copied there and
``aif.ladder.ROOT`` is pointed at it), so the repository's results/ is never touched. Worker processes
read the (identical, SHA-checked) data from the repository root; only the parent process writes.

    python scripts/null_far.py --replicates 20 --workers auto --out null_far.csv
"""

import os

# Before torch is imported (via aif), so that the main process also runs single-threaded kernels.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import contextlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "src"))

import numpy as np
import pandas as pd
import yaml

LADDER = ["L0", "L1", "L3"]
FOLDS = 5


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion (95 % for z = 1.96)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def null_step_config(seed: int) -> dict:
    """The null challenger: one spec change, an iid N(0,1) noise column; common search space only."""
    return {"step": "L3", "kind": "learn", "description": "null challenger",
            "patch": {"features.noise": int(seed)}, "search": {}}


def _seed_list(text: str) -> list[int]:
    return [int(s) for s in str(text).split(",") if s.strip() != ""]


def build_root(root: Path, args, real: Path = HERE) -> None:
    """Copy configs, DECISIONS.md and the data ZIP into ``root`` and write the (overridden) protocol."""
    root.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(root / "results", ignore_errors=True)
    shutil.copytree(real / "configs", root / "configs", dirs_exist_ok=True)
    (root / "docs").mkdir(exist_ok=True)
    shutil.copy2(real / "docs/DECISIONS.md", root / "docs/DECISIONS.md")
    from aif import experiment
    protocol_path = experiment.config_dir(root) / "protocol.yaml"
    protocol = yaml.safe_load((experiment.config_dir(real) / "protocol.yaml").read_text(encoding="utf-8"))
    (root / "data").mkdir(exist_ok=True)
    shutil.copy2(real / protocol["data"]["zip"], root / protocol["data"]["zip"])
    protocol["ladder"]["order"] = list(LADDER)
    tuning, training = protocol["tuning"], protocol["training"]
    if args.n_configs is not None:
        tuning["n_configs"] = int(args.n_configs)
    if args.stage1_seeds is not None:
        tuning["stage1_seeds"] = _seed_list(args.stage1_seeds)
    if args.stage2_seeds is not None:
        tuning["stage2_seeds"] = _seed_list(args.stage2_seeds)
    if args.max_updates is not None:
        training["max_updates"] = int(args.max_updates)
    if args.patience is not None:
        training["patience"] = int(args.patience)
    protocol_path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")


def _workers(value: str) -> int:
    if str(value).lower() == "auto":
        return max(1, (os.cpu_count() or 3) - 2)
    return max(1, int(value))


def _restore(root: Path, snapshot: dict) -> None:
    """Back to the state after L1: drop L3's results and put back ladder.csv, trials.csv and DECISIONS.md."""
    from aif import experiment
    shutil.rmtree(experiment.results_dir(root) / "L3", ignore_errors=True)
    for relative, content in snapshot.items():
        (root / relative).write_bytes(content)


def run_replicates(root: Path, args, workers: int) -> list[dict]:
    from aif import ladder, tune

    for step in ("L0", "L1"):
        tune.run_step(step, workers=workers)
        ladder.decide(step)
        print(f"champion line: {step} decided", flush=True)
    champion = ladder.selection("L1")
    reference = [float(v) for v in champion["fold_val_ce"]]
    keep_rule = ladder.protocol()["ladder"]["keep_rule"]
    from aif import experiment
    prefix = experiment.results_dir(root).relative_to(root).as_posix()
    snapshot = {name: (root / name).read_bytes()
                for name in (f"{prefix}/ladder.csv", f"{prefix}/trials.csv", "docs/DECISIONS.md")}
    rows = []
    for r in range(args.replicates):
        seed = args.seed0 + r
        _restore(root, snapshot)
        (experiment.config_dir(root) / "L3.yaml").write_text(yaml.safe_dump(null_step_config(seed), sort_keys=False),
                                              encoding="utf-8")
        tune.run_step("L3", workers=workers)
        row = ladder.decide("L3")
        scores = [float(v) for v in json.loads(row["folds_json"])]
        diff = np.asarray(scores) - np.asarray(reference)
        rows.append(dict(replicate=r, noise_seed=seed, decision=row["decision"], fold_wins=int(row["fold_wins"]),
                         mean_diff=float(row["mean_fold_diff"]), t_stat=float(row["t_stat"]),
                         old_rule_kept=bool((diff > 0).sum() >= keep_rule["min_fold_wins"] and diff.mean() > 0),
                         **{f"ce_challenger_{f}": v for f, v in enumerate(scores)},
                         **{f"ce_champion_{f}": v for f, v in enumerate(reference)}))
        print(f"replicate {r + 1}/{args.replicates} (noise seed {seed}): {row['decision']}, "
              f"wins {row['fold_wins']}, mean diff {row['mean_fold_diff'] * 1e4:+.1f} bp/yr", flush=True)
    _restore(root, snapshot)
    return rows


def summarize(rows: list[dict], keep_rule: dict) -> dict:
    n = len(rows)
    new = sum(r["decision"] == "kept" for r in rows)
    old = sum(r["old_rule_kept"] for r in rows)
    return dict(replicates=n, accepted=new, far=new / n if n else float("nan"), ci=wilson(new, n),
                old_accepted=old, old_far=old / n if n else float("nan"), old_ci=wilson(old, n),
                mean_diff_bp=float(np.mean([r["mean_diff"] for r in rows])) * 1e4 if n else float("nan"),
                rule=keep_rule)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--protocol", choices=["v1", "v2"], default="v1")
    parser.add_argument("--workers", default="auto", help="int or 'auto' (cpu_count - 2)")
    parser.add_argument("--seed0", type=int, default=1000, help="noise seed of replicate 0")
    parser.add_argument("--out", type=Path, default=None, help="CSV with one row per replicate")
    parser.add_argument("--work-dir", type=Path, default=None, help="temporary project root (default: a temp dir)")
    parser.add_argument("--n-configs", type=int, default=None, help="draws per step (protocol: 50)")
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--stage1-seeds", default=None, help="comma-separated seeds")
    parser.add_argument("--stage2-seeds", default=None, help="comma-separated seeds")
    args = parser.parse_args(argv)
    os.environ["AIF_PROTOCOL"] = args.protocol
    os.environ.pop("AIF_DRY_CHAIN", None)
    if args.protocol == "v2":
        if args.max_updates is not None or args.patience is not None:
            parser.error("v2 tunes fixed updates; --max-updates/--patience apply only to v1")
        if args.out is None:
            args.out = HERE / "results_iter2/null_far.csv"
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    workers = _workers(args.workers)

    from aif import ladder

    if args.protocol == "v2":
        from aif import manifest, tune
        tune.check_protocol_guard()
        manifest.gate()  # bind the production namespace before publishing its null_far.csv

    original = ladder.ROOT
    with contextlib.ExitStack() as stack:
        root = args.work_dir if args.work_dir else Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="null_far_")))
        root = Path(root).resolve()
        if root == original.resolve():
            parser.error("the work directory must not be the repository root")
        if args.work_dir and root.exists() and any(root.iterdir()):
            parser.error(f"--work-dir must be a new or empty directory (its results/ would be replaced): {root}")
        build_root(root, args)
        from aif import manifest
        gate = manifest.gate
        ladder.ROOT = root
        # A simulation in a throw-away root: no run manifest, and the working tree may be dirty.
        manifest.gate = lambda: None
        try:
            rows = run_replicates(root, args, workers)
            keep_rule = ladder.protocol()["ladder"]["keep_rule"]
        finally:
            ladder.ROOT = original
            manifest.gate = gate
    table = pd.DataFrame(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    s = summarize(rows, keep_rule)
    print(f"\nNull challenger (one iid N(0,1) feature) through the nested pipeline, {s['replicates']} replicates")
    print(f"Rule: kept iff fold wins >= {keep_rule['min_fold_wins']} and mean paired diff >= "
          f"{keep_rule['min_mean_diff'] * 1e4:g} bp/yr and paired t >= {keep_rule['min_t_stat']:g}")
    print(f"  accepted {s['accepted']}/{s['replicates']}  FAR {s['far']:.1%}  "
          f"95% Wilson [{s['ci'][0]:.1%}, {s['ci'][1]:.1%}]")
    print(f"  mean of mean paired differences: {s['mean_diff_bp']:+.2f} bp/yr")
    print(f"Old rule (wins >= {keep_rule['min_fold_wins']} and mean > 0), same fold scores: "
          f"accepted {s['old_accepted']}/{s['replicates']}  FAR {s['old_far']:.1%}  "
          f"95% Wilson [{s['old_ci'][0]:.1%}, {s['old_ci'][1]:.1%}]")
    return dict(s, rows=rows)


if __name__ == "__main__":
    main()
