"""Command-line entry point for the pre-registered experiment ladder."""

import os

# Before torch is imported (via aif), so that the main process also runs single-threaded kernels.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import psutil

from aif import final_test, ladder, tune


def _workers(raw, runtime):
    if raw == "auto":
        cpus = psutil.cpu_count(logical=True) or 1
        return max(1, min(cpus - 2, int(psutil.virtual_memory().available / (runtime["gb_per_worker"] * 1024**3))))
    workers = int(raw)
    if workers < 1:
        raise ValueError("--workers must be positive")
    return workers


def _status(p):
    rows = ladder.history()
    decisions = dict(zip(rows.step, rows.decision)) if len(rows) else {}
    print("Step  Fits done/needed  Selected config  Decision")
    for step in p["ladder"]["order"]:
        done, total = tune.fit_budget(step)
        path = ladder.directory(step) / "selection.json"
        selected = ladder.selection(step)["config"].get("config_id", "1/N") if path.exists() else "-"
        print(f"{step:4}  {done:5}/{total:<9} {selected:16} {decisions.get(step, '-')}")
    print("Current champion:", ladder.current_champion()[0] or "none")
    if len(decisions) < len(p["ladder"]["order"]):
        print("Pending fit budgets use the current champion, or the root model before its first decision.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", metavar="Lx|T")
    parser.add_argument("--workers", default="auto", metavar="N|auto")
    for flag in ("dry-run", "status", "estimate", "yes", "final", "rehearse", "print-runtime"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    try:
        tune.check_protocol_guard()
        p = ladder.protocol()
        step = args.step
        if args.rehearse and (step != "T" or args.final or args.dry_run):
            parser.error("--rehearse requires --step T and is incompatible with --final and --dry-run")
        if args.print_runtime:
            print(json.dumps(p["runtime"]))
            return 0
        if args.status:
            _status(p)
            return 0
        if step not in [*p["ladder"]["order"], "T"]:
            parser.error("choose a ladder step with --step Lx or --step T")
        if step == "T" and (not (args.final or args.rehearse) or args.dry_run):
            parser.error("--step T requires --final or --rehearse and cannot be a dry run")
        workers = _workers(args.workers, p["runtime"])
        if args.estimate:
            estimated = tune.estimate(step, workers, dry_run=args.dry_run, rehearse=args.rehearse)
            wall = estimated["estimated_wall_seconds"]
            print(f"Fits remaining: {estimated['fits_remaining']} "
                  f"(selection/final: {estimated['selection_fits_remaining']}, "
                  f"report refits: {estimated['evaluation_refits']})\nSeconds per fit: {estimated['seconds_per_fit']:.3f}")
            print(f"Estimated wall time: {wall / 60:.2f} min ({workers} workers)")
            print(tune.shrinkage_table(p).to_string(index=False))
            return 10 if wall > p["runtime"]["confirm_above_seconds"] else 0
        if step == "T":
            for row in final_test.run_final(final=args.final, rehearse=args.rehearse, workers=workers):
                print(f"{row['policy']}: annual net CE {row['annual_ce']:.6g}")
            return 0
        from aif import evaluate
        if not args.dry_run:
            ladder.predecessor(step)
            order, decided = p["ladder"]["order"], ladder.history()
            later = [s for s in order[order.index(step) + 1:] if len(decided) and s in decided.step.values]
            if later:  # refuse before any file of an already decided step is touched
                raise ladder.LadderError(f"{step} cannot be re-run after later decisions: {', '.join(later)}")
        out = ladder.directory(step, args.dry_run)
        previous = ladder.selection(step, args.dry_run) if (out / "selection.json").exists() else None
        selected = previous
        if previous is None or ladder.step_config(step)["kind"] in ("learn", "overlay"):
            selected = tune.run_step(step, workers=workers, dry_run=args.dry_run)
        changed = previous != selected
        if (changed and not args.dry_run) or not all((out / name).is_file() for name in evaluate.OUTPUTS):
            evaluate.evaluate_step(step, dry_run=args.dry_run, workers=workers)
        decision = "dry run"
        if not args.dry_run:
            rows = ladder.history()
            doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
            if (not changed and len(rows) and step in rows.step.values and f"| {step} |" in doc
                    and (out.parent / "ladder.png").exists()):
                decision = rows.loc[rows.step == step, "decision"].item()
            else:
                decision = ladder.decide(step)["decision"]
        print(f"{step} {decision} | annual net CE {selected['score']:.6g} | "
              f"{selected['n_configs_step']} configurations | {out}")
    except ladder.NoOpStep as exc:
        # Refused before any tuning: the change cannot affect the champion's model class.
        print(f"{exc}")
        if not (args.estimate or args.dry_run):
            row = ladder.record_not_applicable(exc.step, exc.reason)
            print(f"{exc.step} recorded as not applicable; the champion stays {row['champion_before']}.")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
